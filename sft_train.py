"""
SFT Training Script for Qwen3-8B on STARK spatiotemporal reasoning.
Uses unsloth + TRL SFTTrainer with LoRA (4-bit quantization).

References:
  [1] Hu et al. LoRA: Low-Rank Adaptation of LLMs. ICLR 2022.
  [2] Dettmers et al. QLoRA. NeurIPS 2023.
  [3] Quan et al. STARK Benchmark. arXiv:2505.11618, 2025.

Example usage in a compatible GPU environment:
  python sft_train.py \
      --model_path Qwen/Qwen3-8B \
      --data_path  ./sft_dataset.jsonl \
      --output_dir ./sft_checkpoints
"""

import argparse
import json
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model_path", default="Qwen/Qwen3-8B")
parser.add_argument("--data_path",  default="./sft_dataset.jsonl")
parser.add_argument("--output_dir", default="./sft_checkpoints")
parser.add_argument("--max_seq_length", type=int, default=2048)
parser.add_argument("--lora_r",     type=int, default=16)
parser.add_argument("--lora_alpha", type=int, default=16)
parser.add_argument("--lr",         type=float, default=2e-4)
parser.add_argument("--epochs",     type=int, default=3)
parser.add_argument("--batch_size", type=int, default=2)
parser.add_argument("--grad_accum", type=int, default=4)
args = parser.parse_args()

print("=" * 60)
print(f"Model:      {args.model_path}")
print(f"Data:       {args.data_path}")
print(f"Output:     {args.output_dir}")
print(f"LoRA rank:  {args.lora_r}")
print(f"Epochs:     {args.epochs}")
print("=" * 60)

# ---------------------------------------------------------------------------
# Load model (4-bit QLoRA via unsloth) [Ref 2]
# ---------------------------------------------------------------------------
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=args.model_path,
    max_seq_length=args.max_seq_length,
    load_in_4bit=True,
    dtype=None,          # auto-detect
)

# Apply LoRA adapters [Ref 1]
model = FastLanguageModel.get_peft_model(
    model,
    r=args.lora_r,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=args.lora_alpha,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# ---------------------------------------------------------------------------
# Load dataset (JSONL, one record per line) — Batch technique: streaming JSONL
# ---------------------------------------------------------------------------
raw = [json.loads(line) for line in open(args.data_path, encoding="utf-8")]
print(f"Loaded {len(raw)} training records.")

# Format each record as a single text string for SFT
# Both instruction and response are serialized here. This snapshot does not explicitly mask instruction tokens.
EOS = tokenizer.eos_token or "</s>"

def format_record(r):
    return {
        "text": (
            "<|im_start|>user\n" + r["instruction"] + "<|im_end|>\n"
            "<|im_start|>assistant\n" + r["output"] + EOS + "<|im_end|>\n"
        )
    }

dataset = Dataset.from_list([format_record(r) for r in raw])
print("Sample text (first 300 chars):")
print(dataset[0]["text"][:300])
print("...")

# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------
training_args = SFTConfig(
    output_dir=args.output_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    max_seq_length=args.max_seq_length,
    dataset_text_field="text",
    logging_steps=5,
    save_steps=50,
    save_total_limit=2,
    bf16=True,
    optim="adamw_8bit",
    seed=42,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset,
)

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
print("\nStarting SFT training...")
trainer_stats = trainer.train()

print("\nTraining complete.")
print(f"  Runtime:      {trainer_stats.metrics['train_runtime']:.1f}s")
print(f"  Train loss:   {trainer_stats.metrics['train_loss']:.4f}")

# Save final LoRA adapter
adapter_path = args.output_dir + "/final_adapter"
model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)
print(f"  Adapter saved to: {adapter_path}")
