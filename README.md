# Qwen3-8B for Spatiotemporal Reasoning

A collaborative research project under the supervision of Flora Salim,
investigating post-training and tool-augmented spatial and temporal reasoning
for Qwen3-8B on the STARK benchmark.

**Individual contribution:** I was responsible for the implementation of the
project's codebase, including synthetic SFT data construction, parameter-efficient
supervised fine-tuning, GRPO reinforcement learning, the LangGraph reasoning
agent, deterministic reasoning tools, and model evaluation. The overall
research effort was collaborative.

## Project overview

The project explores whether a text-only language model can better address tasks
that combine spatial predicates, temporal interval relations, direction and
distance. It compares base-model inference with post-trained and
tool-augmented inference.

    Error analysis -> Synthetic reasoning data -> LoRA / SFT -> GRPO
                                                      |
                                                      v
          STARK evaluation <- Model inference + optional LangGraph tools

The two complementary approaches are:

- **Post-training:** supervised fine-tuning (SFT) and group relative policy
  optimization (GRPO) using Qwen3-8B and parameter-efficient LoRA adapters.
- **Tool-augmented inference:** a LangGraph workflow with rule-based routing,
  an LLM fallback, deterministic geometry and interval tools, and a bounded
  reflection step.

## Implementation

| Component | Files | Purpose |
| --- | --- | --- |
| Data construction | `build_sft_dataset.py`, `generate_sft_compound.py` | Construct synthetic reasoning examples and associated labels |
| Optional data generation | `generate_sft_with_gemini.py` | Historical API-assisted reasoning-data construction |
| Supervised fine-tuning | `sft_train.py` | 4-bit quantized Qwen3-8B, LoRA, Unsloth and TRL |
| Reinforcement learning | `train_rl.py` | Resume from an SFT adapter or initialize LoRA; train with GRPO and a label/format reward |
| Agent | `langgraph_agent.py` | Route questions, invoke tools, inject results and perform bounded reflection |
| Tools | `tools/` | Geometry parsing, spatial predicates, Allen interval algebra, bearing and distance |
| Evaluation | `evaluate.py` | Base or tool-augmented inference, answer extraction, accuracy and format failures |
| Unit checks | `tests/` | Small CPU checks of temporal relations and bearing calculations |

### Training configuration (historical script defaults)

| | SFT | GRPO |
| --- | --- | --- |
| Base model | Qwen3-8B | Qwen3-8B |
| Fine-tuning | 4-bit + LoRA | 4-bit + LoRA |
| Learning rate | 2e-4 | 5e-6 |
| Epochs | 3 | 3 |
| LoRA rank | 16 | Resume SFT adapter or use fresh LoRA |
| Samples per prompt | Not applicable | 4 completions |
| Reward | Not applicable | +1 correct, -1 incorrect, -0.5 malformed |

These are settings visible in the supplied training scripts, not a claim that
they have been rerun or that they produce a particular level of accuracy.

## Lightweight checks

The temporal and bearing tests can run without a GPU or external API:

```bash
python -m unittest discover -s tests -v
```

The local data generators can be inspected separately. They generate synthetic
examples rather than distributing the original dataset. Run these commands in
a clean working copy because the first generator writes `sft_dataset.jsonl`:

```bash
python build_sft_dataset.py
python generate_sft_compound.py --output sft_dataset.jsonl --append
```

In this packaging review, the two local generators successfully produced 300
JSONL records across 10 task types (155 positive and 145 negative labels),
with unique record IDs and the expected fields. This smoke test verifies data
construction and schema, not the semantic correctness of every generated label.

The optional historical Gemini generator requires a compatible API client and
a valid key in the `GEMINI_API_KEY` environment variable. No API credentials
are included in this repository.

## GPU execution notes

The original code used GPU training and evaluation environments. The
`requirements-*.txt` files list major packages by workflow, not a reproduced
environment lockfile. Select mutually compatible Python, CUDA, PyTorch,
Transformers, PEFT, TRL and Unsloth releases for the intended hardware.

The original server-specific paths have been replaced with model identifiers or
working-directory paths. A compatible local model directory may be provided
instead. Example commands, once dependencies and data are prepared:

```bash
python sft_train.py --model_path Qwen/Qwen3-8B --data_path sft_dataset.jsonl --output_dir sft_checkpoints
BASE_MODEL_PATH=Qwen/Qwen3-8B SFT_CHECKPOINT_PATH=./sft_checkpoints python train_rl.py
python evaluate.py --mode baseline --data_dir ./STARK_10k --model_path Qwen/Qwen3-8B
```

GPU training and full benchmark evaluation have not been rerun for this
portfolio snapshot. Model weights, original data, generated datasets,
individual predictions, internal reports and historical logs are not included.
Only the source code and lightweight unit checks are distributed here.

## Evaluation scope and limitations

- Historical baseline and tool-augmented results used different evaluated
  sample sets. A matched held-out split and a consistent scoring policy are
  necessary before drawing quantitative conclusions.
- The SFT snapshot serializes instruction and response as a single training
  sequence and does not explicitly implement response-only loss masking.
- Historical GRPO diagnostics indicated limited reward variation. Successful
  checkpoint creation does not establish substantial policy improvement.
- The evaluation snapshot reparses raw model output in both modes, including
  the agent mode, rather than using the agent's structured final answer;
  the choice of scoring policy should be fixed before a new comparison.
- The small CPU tests verify individual deterministic operations only, not
  LangGraph behavior or language-model benchmark performance.

## Method and benchmark attribution

The project builds on the STARK benchmark (Quan et al.), Qwen3-8B, LoRA
(Hu et al.), QLoRA (Dettmers et al.), GRPO, Allen interval algebra, and the
LangGraph and Shapely libraries. This research implementation builds on established methods and does not claim
authorship of those methods or the benchmark. Selected original code comments preserve source attributions.
