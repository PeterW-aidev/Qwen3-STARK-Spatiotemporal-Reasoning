"""
STARK Benchmark Evaluation Script.

Compares two modes on STARK_10k:
  baseline  — raw Qwen3 LLM (no tools)
  langgraph — LangGraph tool-augmented agent

Usage (GPU):
    python evaluate.py --mode langgraph --data_dir ./STARK_10k
    python evaluate.py --mode baseline  --data_dir ./STARK_10k

Usage (mock / CPU):
    python evaluate.py --mock --mode langgraph --n 5 --data_dir ./STARK_10k
    python evaluate.py --mock --mode baseline  --n 5 --data_dir ./STARK_10k --task during

Output:
    stark_eval_<mode>_<timestamp>.jsonl   — per-question log
    Printed accuracy per task + overall
"""

import argparse
import csv
import faulthandler
import json
import os
import re
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Answer parsing
# ---------------------------------------------------------------------------

def parse_answer_label(raw) -> int:
    """Parse ground-truth answer from CSV (stored as '[1.0]' or '[0.0]')."""
    s = str(raw).strip().strip("[]").strip()
    return 1 if float(s) >= 0.5 else 0


def extract_prediction(text: str):
    """Extract 0/1 prediction from LLM output.

    Returns int (0 or 1) on success, or None when the output contains no
    recognisable answer format.  None is treated as a format failure (NaN):
    it enters the denominator but never the numerator.
    """
    m = re.search(r'\[RESULTS_START\]\s*\[(\d+\.?\d*)\]\s*\[RESULTS_END\]', text)
    if m:
        return 1 if float(m.group(1)) >= 0.5 else 0
    m = re.search(r'\b([01])\b', text)
    if m:
        return int(m.group(1))
    return None  # format failure — caller treats as always wrong


# ---------------------------------------------------------------------------
# Baseline: plain LLM (no tools)
# ---------------------------------------------------------------------------

_BASELINE_SYSTEM = (
    "You are a helpful AI assistant for spatial-temporal reasoning. "
    "No coding is allowed. Reason step by step and answer the question. "
    "Always end your response with: [RESULTS_START] [0] [RESULTS_END] or "
    "[RESULTS_START] [1] [RESULTS_END]."
)


def run_baseline(question: str, model, tokenizer) -> str:
    """Run plain Qwen3 on the question, return raw LLM output."""
    if model is None or tokenizer is None:
        return f"[Mock Baseline]\n[RESULTS_START] [0] [RESULTS_END]"

    prompt = (
        "<|im_start|>system\n" + _BASELINE_SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\n" + question + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
        )
    return tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def iter_task_questions(data_dir: str, task_filter: Optional[str], n: int):
    """
    Yield (task_name, question, label) tuples from STARK_10k CSV files.

    data_dir: path to directory containing task subdirectories
    task_filter: if set, only yield questions from this task directory
    n: max questions per task (0 = all)
    """
    root = Path(data_dir)
    tasks = sorted(
        d for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )

    for task_dir in tasks:
        task_name = task_dir.name
        if task_filter and task_name != task_filter:
            continue

        csv_files = sorted(task_dir.glob("*.csv"), key=lambda p: int(p.stem))
        if n > 0:
            csv_files = csv_files[:n]

        for csv_path in csv_files:
            try:
                with open(csv_path, newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                if not rows:
                    continue
                row = rows[0]
                question = row.get("query", "").strip()
                label = parse_answer_label(row.get("answer", "0"))
                if question:
                    yield task_name, question, label
            except Exception as e:
                print(f"  [WARN] skipping {csv_path}: {e}")


def log(message: str):
    print(message, flush=True)


def _normalize_local_path(path_str: str) -> str:
    path = Path(path_str).expanduser()
    return str(path.resolve()) if path.exists() else path_str


def _local_files_only_kwargs(path_str: str) -> dict:
    path = Path(path_str).expanduser()
    return {"local_files_only": True} if path.exists() else {}


@contextmanager
def _temporarily_disable_hf_endpoint(*candidate_paths: str):
    """Avoid accidental Hub/mirror resolution when both base and adapter are local."""
    should_disable = all(
        Path(path_str).expanduser().exists()
        for path_str in candidate_paths
        if path_str
    )
    saved_env = {}
    if should_disable:
        for env_name in ("HF_ENDPOINT", "HUGGINGFACE_HUB_BASE_URL"):
            if env_name in os.environ:
                saved_env[env_name] = os.environ.pop(env_name)
    try:
        yield
    finally:
        for env_name, value in saved_env.items():
            os.environ[env_name] = value


def _resolve_device_map(device_map_arg: Optional[str], torch):
    """
    On a single GPU, prefer placing the whole model on that GPU instead of
    going through Accelerate's auto-dispatch path, which can interact badly
    with PEFT adapter injection.
    """
    if device_map_arg:
        if device_map_arg == "auto":
            return "auto"
        if device_map_arg in {"0", "cuda:0"}:
            return 0
        return device_map_arg

    if torch.cuda.is_available() and torch.cuda.device_count() == 1:
        return 0
    return "auto"


def _print_hf_device_map(model):
    if hasattr(model, "hf_device_map"):
        placements = Counter(str(v) for v in model.hf_device_map.values())
        log(f"  hf_device_map: {dict(placements)}")


def _inspect_target_module_matches(model, target_modules):
    module_names = [name for name, _ in model.named_modules()]
    suffix_matches = {}
    for target in sorted(target_modules):
        matches = [name for name in module_names if name.endswith(f".{target}") or name == target]
        suffix_matches[target] = matches[:8]

    model_type = getattr(getattr(model, "config", None), "model_type", None)
    log(f"  Base model class : {model.__class__.__name__}")
    log(f"  Base model type  : {model_type}")
    for target, matches in suffix_matches.items():
        log(f"  Match {target:<10}: {len(matches)} sample={matches}")

    if not any(suffix_matches.values()):
        interesting = [
            name for name in module_names
            if any(token in name for token in ("proj", "attn", "mlp", "gate", "up_", "down_"))
        ]
        log("  No adapter target modules matched the loaded base model.")
        log(f"  Sample module names: {interesting[:40]}")


def _load_adapter_state_dict(model_path: str):
    adapter_safe_path = Path(model_path) / "adapter_model.safetensors"
    if adapter_safe_path.exists():
        from safetensors.torch import load_file as safe_load_file

        return safe_load_file(str(adapter_safe_path), device="cpu")

    adapter_bin_path = Path(model_path) / "adapter_model.bin"
    if adapter_bin_path.exists():
        import torch

        return torch.load(adapter_bin_path, map_location="cpu")

    raise FileNotFoundError(
        f"Could not find adapter weights in '{model_path}'. "
        "Expected adapter_model.safetensors or adapter_model.bin."
    )


def _load_lora_with_peft(base_model, model_path: str, adapter_kwargs: dict):
    from peft import PeftConfig, PeftModel

    peft_config = PeftConfig.from_pretrained(model_path, **adapter_kwargs)
    log("Loading LoRA adapter with PEFT...")
    t0 = time.time()
    model = PeftModel.from_pretrained(
        base_model,
        model_path,
        config=peft_config,
        is_trainable=False,
        low_cpu_mem_usage=True,
        autocast_adapter_dtype=False,
        **adapter_kwargs,
    )
    log(f"LoRA adapter loaded with PEFT in {time.time() - t0:.1f}s")
    return model


def _load_lora_manually(base_model, adapter_config_path: Path, model_path: str):
    from peft import PeftConfig, PeftModel
    from peft.utils import set_peft_model_state_dict

    with open(adapter_config_path, encoding="utf-8") as f:
        config_dict = json.load(f)

    config_dict.pop("runtime_config", None)
    peft_config = PeftConfig.from_peft_type(**config_dict)
    peft_config.inference_mode = True
    if getattr(peft_config, "target_modules", None):
        _inspect_target_module_matches(base_model, peft_config.target_modules)

    log("Loading LoRA adapter state dict...")
    t0 = time.time()
    adapter_state_dict = _load_adapter_state_dict(model_path)
    log(
        f"Adapter state dict loaded in {time.time() - t0:.1f}s "
        f"({len(adapter_state_dict)} tensors)"
    )

    log("Wrapping base model with PeftModel...")
    t0 = time.time()
    model = PeftModel(
        base_model,
        peft_config,
        adapter_name="default",
        autocast_adapter_dtype=False,
        low_cpu_mem_usage=True,
    )
    log(f"PeftModel wrapper created in {time.time() - t0:.1f}s")

    log("Copying LoRA weights into injected modules...")
    t0 = time.time()
    load_result = set_peft_model_state_dict(
        model,
        adapter_state_dict,
        adapter_name="default",
        low_cpu_mem_usage=True,
    )
    log(f"LoRA weights copied in {time.time() - t0:.1f}s")

    missing = getattr(load_result, "missing_keys", None)
    unexpected = getattr(load_result, "unexpected_keys", None)
    if missing:
        log(f"  Missing adapter keys: {len(missing)}")
    if unexpected:
        log(f"  Unexpected adapter keys: {len(unexpected)}")
    log(f"  Load result: {load_result}")

    if hasattr(model, "set_adapter"):
        try:
            model.set_adapter("default")
        except Exception:
            pass

    return model



# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(args, model, tokenizer, app):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = f"stark_eval_{args.mode}_{timestamp}.jsonl"

    task_stats = {}   # task_name → {"correct": int, "total": int}
    total_correct = 0
    total_count = 0

    with open(log_path, "w", encoding="utf-8") as log_f:
        for task_name, question, label in iter_task_questions(
            args.data_dir, args.task, args.n
        ):
            # --- run model ---
            if args.mode == "baseline":
                llm_output = run_baseline(question, model, tokenizer)
                tool_hint = ""
                task_type = "none"
            else:  # langgraph
                result = app.invoke({
                    "question": question,
                    "dataset_name": task_name,
                })
                llm_output = result.get("llm_output", "")
                tool_hint  = result.get("tool_hint", "")
                task_type  = result.get("task_type", "none")

            pred = extract_prediction(llm_output)
            # None = format failure (NaN): always wrong — enters denominator only
            correct = 0 if pred is None else int(pred == label)

            # --- log ---
            record = {
                "task":       task_name,
                "question":   question[:200],
                "label":      label,
                "pred":       pred,   # None means NaN / format failure
                "correct":    correct,
                "is_nan":     pred is None,
                "task_type":  task_type,
                "tool_hint":  tool_hint[:200] if tool_hint else "",
            }
            log_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            # --- stats ---
            if task_name not in task_stats:
                task_stats[task_name] = {"correct": 0, "total": 0}
            task_stats[task_name]["correct"] += correct
            task_stats[task_name]["total"]   += 1
            total_correct += correct
            total_count   += 1

            if total_count % 50 == 0:
                print(f"  [{total_count}] running acc = "
                      f"{total_correct/total_count:.3f}")

    # --- print summary ---
    print(f"\n{'='*60}")
    print(f"Mode: {args.mode}   Log: {log_path}")
    print(f"{'Task':<45} {'Acc':>6}  ({'{correct}/{total}'})")
    print(f"{'-'*60}")
    for task_name, s in sorted(task_stats.items()):
        acc = s["correct"] / s["total"] if s["total"] else 0
        print(f"  {task_name:<43} {acc:6.3f}  ({s['correct']}/{s['total']})")
    print(f"{'-'*60}")
    overall = total_correct / total_count if total_count else 0
    print(f"  {'OVERALL':<43} {overall:6.3f}  ({total_correct}/{total_count})")
    print(f"{'='*60}\n")

    return overall


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate STARK benchmark")
    parser.add_argument("--mode",     choices=["baseline", "langgraph"],
                        default="langgraph")
    parser.add_argument("--data_dir", default="./STARK_10k",
                        help="Path to STARK_10k directory")
    parser.add_argument("--task",     default=None,
                        help="Evaluate only this task directory (e.g. 'during')")
    parser.add_argument("--n",        type=int, default=0,
                        help="Max questions per task (0 = all)")
    parser.add_argument("--mock",     action="store_true",
                        help="Mock mode (no GPU/model required)")
    parser.add_argument("--model_path", default="Qwen/Qwen3-8B",
                        help="Path to model weights or LoRA adapter checkpoint directory")
    parser.add_argument("--base_model_path", default="Qwen/Qwen3-8B",
                        help="Base model path (required when --model_path is a LoRA checkpoint)")
    parser.add_argument(
        "--device_map",
        default=None,
        help="Override device_map. Examples: auto, 0, cuda:0. "
             "Default: use GPU 0 on single-GPU setups, otherwise auto.",
    )
    parser.add_argument(
        "--adapter_load_impl",
        choices=["manual", "peft"],
        default="manual",
        help="How to load a local LoRA checkpoint. "
             "'manual' bypasses PeftModel.from_pretrained and is more robust "
             "for local 4-bit inference.",
    )
    parser.add_argument(
        "--debug_load",
        action="store_true",
        help="Dump Python stack traces periodically while the model is loading.",
    )
    args = parser.parse_args()

    model = tokenizer = app = None

    if not args.mock:
        if args.debug_load:
            faulthandler.enable()
            faulthandler.dump_traceback_later(60, repeat=True)

        log("Loading model...")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        device_map = _resolve_device_map(args.device_map, torch)

        # Detect LoRA adapter checkpoint (has adapter_config.json, not full model weights)
        model_path = _normalize_local_path(args.model_path)
        base_model_path = _normalize_local_path(args.base_model_path)
        adapter_config_path = Path(model_path) / "adapter_config.json"
        if adapter_config_path.exists():
            from peft import PeftConfig, PeftModel
            with open(adapter_config_path) as f:
                adapter_cfg = json.load(f)
            base_path = base_model_path
            if not Path(base_path).exists():
                base_path = adapter_cfg.get("base_model_name_or_path", base_path)
            base_path = _normalize_local_path(base_path)
            base_kwargs = _local_files_only_kwargs(base_path)
            adapter_kwargs = _local_files_only_kwargs(model_path)
            print(f"LoRA checkpoint detected.")
            log(f"  Base model : {base_path}")
            log(f"  Adapter    : {model_path}")
            log(f"  Device map : {device_map}")
            log(f"  Load impl  : {args.adapter_load_impl}")
            with _temporarily_disable_hf_endpoint(base_path, model_path):
                tokenizer = AutoTokenizer.from_pretrained(
                    base_path,
                    trust_remote_code=True,
                    **base_kwargs,
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_path,
                    quantization_config=bnb_config,
                    device_map=device_map,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    **base_kwargs,
                )
                _print_hf_device_map(base_model)
                if args.adapter_load_impl == "manual":
                    model = _load_lora_manually(
                        base_model,
                        adapter_config_path,
                        model_path,
                    )
                else:
                    model = _load_lora_with_peft(
                        base_model,
                        model_path,
                        adapter_kwargs,
                    )
        else:
            base_kwargs = _local_files_only_kwargs(model_path)
            log(f"Loading base model from: {model_path}")
            log(f"  Device map : {device_map}")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                **base_kwargs,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map=device_map,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                **base_kwargs,
            )
            _print_hf_device_map(model)

        model.eval()
        if args.debug_load:
            faulthandler.cancel_dump_traceback_later()
        log("Model loaded.")

    if args.mode == "langgraph":
        from langgraph_agent import build_graph
        app = build_graph(model=model, tokenizer=tokenizer)

    run_evaluation(args, model, tokenizer, app)


if __name__ == "__main__":
    main()
