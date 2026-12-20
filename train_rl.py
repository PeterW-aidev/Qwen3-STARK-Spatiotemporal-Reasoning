"""
GRPO Reinforcement Learning Training for STARK Benchmark.

Usage (on AutoDL RTX 5090):
    python train_rl.py

Pipeline:
    1. Load Qwen3-8B with 4-bit quantization (bitsandbytes NF4) + LoRA (PEFT)
    2. Load sft_dataset.jsonl as RL training prompts
    3. For each prompt, sample 4 completions
    4. Score each completion with reward_fn (correct=+1, wrong=-1, bad format=-0.5)
    5. Compute group-relative advantage, backpropagate, update LoRA weights
"""

import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import (
    PeftConfig,
    PeftModel,
    get_peft_model,
    LoraConfig,
    prepare_model_for_kbit_training,
)
from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig


# ---------------------------------------------------------------------------
# 1. Resolve model / adapter paths
#    If `SFT_CHECKPOINT_PATH` points to a trainer output root containing
#    `checkpoint-*` folders, we continue RL from the latest adapter checkpoint.
#    Otherwise we start from the base model with a fresh LoRA adapter.
# ---------------------------------------------------------------------------
DEFAULT_BASE_MODEL_PATH = "Qwen/Qwen3-8B"
DEFAULT_SFT_CHECKPOINT_PATH = "./sft_checkpoints"


def _checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.rsplit("-", 1)[-1])
    except ValueError:
        return -1


def resolve_adapter_path(path_str: str | None) -> str | None:
    if not path_str:
        return None

    path = Path(path_str).expanduser()
    if not path.exists():
        return None

    if (path / "adapter_config.json").exists():
        return str(path)

    checkpoints = [
        p for p in path.glob("checkpoint-*")
        if p.is_dir() and (p / "adapter_config.json").exists()
    ]
    if not checkpoints:
        return None

    checkpoints.sort(key=_checkpoint_step)
    return str(checkpoints[-1])


base_model_path = os.environ.get("BASE_MODEL_PATH", DEFAULT_BASE_MODEL_PATH)
sft_checkpoint_path = os.environ.get("SFT_CHECKPOINT_PATH", DEFAULT_SFT_CHECKPOINT_PATH)
adapter_path = resolve_adapter_path(sft_checkpoint_path)


# ---------------------------------------------------------------------------
# 2. Load model with bitsandbytes 4-bit quantization
#    Use bf16 as the 4-bit compute dtype, then let PEFT prepare the model
#    for k-bit training (freezes base weights and upcasts non-quantized
#    parameters to stable training dtypes).
# ---------------------------------------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

# Apply LoRA via standard PEFT (not unsloth)
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0,
    bias="none",
    task_type="CAUSAL_LM",
)

if adapter_path is not None:
    peft_config = PeftConfig.from_pretrained(adapter_path)
    if "BASE_MODEL_PATH" in os.environ:
        print(f"Using BASE_MODEL_PATH override: {base_model_path}")
    elif Path(base_model_path).exists():
        if peft_config.base_model_name_or_path and peft_config.base_model_name_or_path != base_model_path:
            print(
                "Ignoring base model path stored in adapter config "
                f"({peft_config.base_model_name_or_path}) and using local path {base_model_path}"
            )
    elif peft_config.base_model_name_or_path:
        base_model_path = peft_config.base_model_name_or_path

    tokenizer_source = os.environ.get("TOKENIZER_PATH", base_model_path)
    print(f"Loading tokenizer from: {tokenizer_source}")
    print(f"Loading base model from: {base_model_path}")
    print(f"Loading SFT adapter from: {adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
else:
    print(f"No SFT adapter found under {sft_checkpoint_path}; starting from base model LoRA.")
    print(f"Loading base model from: {base_model_path}")

    tokenizer_source = os.environ.get("TOKENIZER_PATH", base_model_path)
    print(f"Loading tokenizer from: {tokenizer_source}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, lora_config)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if tokenizer.pad_token_id is not None:
    model.config.pad_token_id = tokenizer.pad_token_id

model.print_trainable_parameters()

# Qwen3 passes `hidden_states` directly into `lm_head` without aligning dtypes.
# Under 4-bit + PEFT this can leave `hidden_states` as fp32 while `lm_head`
# is bf16, or vice versa, which crashes inside `F.linear`.
def _align_lm_head_input_dtype(module, args):
    if not args:
        return None
    hidden_states = args[0]
    target_dtype = module.weight.dtype
    if hidden_states.dtype != target_dtype:
        hidden_states = hidden_states.to(target_dtype)
    return (hidden_states,) + args[1:]


lm_head = model.get_base_model().lm_head
lm_head.register_forward_pre_hook(_align_lm_head_input_dtype)
print(f"lm_head dtype alignment hook registered, weight dtype: {lm_head.weight.dtype}")

# Required by TRL GRPOTrainer internals
model.warnings_issued = {}


# ---------------------------------------------------------------------------
# 2. Reward function
# ---------------------------------------------------------------------------
def parse_answer(text):
    """Extract the predicted 0/1 value from model output."""
    match = re.search(r'\[RESULTS_START\]\s*\[(\d+\.?\d*)\]\s*\[RESULTS_END\]', text)
    if match:
        return float(match.group(1))
    return None


def reward_fn(completions, ground_truth, **kwargs):
    """
    GRPO reward function.
    completions  : list of model output strings (N samples per prompt)
    ground_truth : list of ground truth labels (repeated N times)
    Returns list of float rewards.
    """
    rewards = []
    for output, gt in zip(completions, ground_truth):
        pred = parse_answer(output)
        gt_val = float(str(gt).replace("[", "").replace("]", "").strip())

        if pred is None:
            rewards.append(-0.5)       # malformed output, no answer found
        elif abs(pred - gt_val) < 1e-6:
            rewards.append(+1.0)       # correct
        else:
            rewards.append(-1.0)       # wrong answer

    return rewards


# ---------------------------------------------------------------------------
# 3. Load dataset
# ---------------------------------------------------------------------------
raw = load_dataset("json", data_files="sft_dataset.jsonl", split="train")

def format_prompt(example):
    """Format as a chat prompt without the answer (model must generate it)."""
    prompt = (
        "<|im_start|>system\n"
        "You are a helpful AI assistant. No coding or tools are allowed."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "{}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    ).format(example["instruction"])
    return {
        "prompt": prompt,
        "ground_truth": str(example["gt"]),
    }

dataset = raw.map(format_prompt)


# ---------------------------------------------------------------------------
# 4. GRPO training
# ---------------------------------------------------------------------------
training_args = GRPOConfig(
    output_dir="./rl_checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-6,
    num_generations=4,              # sample 4 outputs per prompt
    max_completion_length=512,      # max tokens to generate per completion
    temperature=0.8,                # diversity in sampling
    bf16=True,
    gradient_checkpointing=False,   # avoid GradientCheckpointingLayer compat issues
    logging_steps=5,
    save_steps=50,
    report_to="none",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,     # TRL 0.24+ uses processing_class, not tokenizer
    reward_funcs=reward_fn,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()
print("GRPO done. Checkpoint saved to ./rl_checkpoints")
