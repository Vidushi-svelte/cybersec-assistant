# Cybersec Assistant

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--1.5B--Instruct-6C5CE7?logo=huggingface&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Dataset](https://img.shields.io/badge/Dataset-Trendyol%20Cybersec-FF9F43?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset)
[![Method](https://img.shields.io/badge/Method-4--bit%20QLoRA-00B894)](training/train_lora.py)
[![Stack](https://img.shields.io/badge/PyTorch-Transformers%20%7C%20PEFT-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![GPU](https://img.shields.io/badge/Trained%20On-NVIDIA%20RTX%204090-76B900?logo=nvidia&logoColor=white)](configs/train_config.yaml)
[![Truncation](https://img.shields.io/badge/Test%20Truncation-0%2F15-2EA44F)](results/quality_comparison.json)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-14%20Passed-2EA44F)](tests/test_pipeline.py)

Domain-adapted cybersecurity Q&A assistant built by fine-tuning **`Qwen/Qwen2.5-1.5B-Instruct`** on **`Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset`** using **4-bit QLoRA** with assistant-only (`-100`) loss masking, followed by FP16 LoRA merging, automated evaluation, and interactive CLI inference.

---

## Demo & Execution Proof

### Live Interactive Chat (`python inference/chat.py`)

![Cybersec Assistant Live Chat](assets/chat_demo.png)

<details>
<summary><b>Verified Terminal Logs (Training, Perplexity & Quality Check)</b></summary>

```text
508/508 [21:41<00:00, 2.56s/it]
{'eval_loss': '1.354', 'eval_runtime': '11.03', 'eval_samples_per_second': '20.39', 'eval_steps_per_second': '5.166', 'epoch': '2'}
{'train_runtime': '1302', 'train_samples_per_second': '6.223', 'train_steps_per_second': '0.39', 'train_loss': '1.43', 'epoch': '2'}
Saved LoRA adapter to models/qwen2.5-1.5b-cybersec-lora

Merging models/qwen2.5-1.5b-cybersec-lora into Qwen/Qwen2.5-1.5B-Instruct...
Saved merged model to models/qwen2.5-1.5b-cybersec-merged

Perplexity (Qwen/Qwen2.5-1.5B-Instruct): 100%|██████████| 64/64 [00:01<00:00, 40.07it/s]
Model: Qwen/Qwen2.5-1.5B-Instruct | Tokens: 9125 | Perplexity: 17.6124

Perplexity (models/qwen2.5-1.5b-cybersec-merged): 100%|██████████| 64/64 [00:01<00:00, 42.32it/s]
Model: models/qwen2.5-1.5b-cybersec-merged | Tokens: 9125 | Perplexity: 17.9068

Quality (Qwen/Qwen2.5-1.5B-Instruct): 100%|██████████| 15/15 [01:45<00:00, 7.07s/it]
Quality (models/qwen2.5-1.5b-cybersec-merged): 100%|██████████| 15/15 [01:01<00:00, 4.11s/it]
Saved quality comparison to results/quality_comparison.json
```

</details>

---

## Project Structure

- `configs/train_config.yaml` — Model, dataset split, LoRA, and training hyperparameters.
- `datasets/preprocess.py` — Cleans double-escaped newlines/quotes (`\n`, `\"`), normalizes the system prompt, deduplicates via SHA-256, and writes `train.jsonl` / `validation.jsonl` / `test.jsonl`.
- `training/train_lora.py` — 4-bit NF4 QLoRA supervised fine-tuning with `-100` prompt loss masking, automatic `bf16`/`fp16` precision selection, and best-checkpoint selection (`--smoke-test` supported).
- `training/merge_lora.py` — Merges the trained LoRA adapter into a standalone FP16 Hugging Face model.
- `evaluation/perplexity.py` — Evaluates token-level perplexity on `Salesforce/wikitext` (`wikitext-2-raw-v1`) to verify no catastrophic forgetting.
- `evaluation/quality_check.py` — Compares base vs. merged models on 15 held-out test prompts for empty responses, truncation (`max_new_tokens=768`), and 5-gram repetition, saving `results/quality_comparison.json`.
- `evaluation/llm_judge.py` — Optional blind, double-pass, position-swapped LLM-as-a-Judge (supports OpenAI-compatible APIs and native Gemini REST via `.env`).
- `inference/chat.py` — Interactive CLI chat using the merged FP16 model.
- `tests/test_pipeline.py` — Offline `unittest` suite covering preprocessing, `-100` masking, repetition scoring, and judge parsing.
- `.pre-commit-config.yaml` — Automated Git hooks for Ruff linting/formatting, YAML/JSON/large-file/secret checks, and offline unit tests.
- `notebooks/kaggle_runner.ipynb` — Step-by-step Kaggle T4 notebook runner.

---

## Pipeline & Quickstart

Run all commands from the repository root (`cybersec-assistant/`) with Python `>= 3.10` and an NVIDIA CUDA GPU:

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[eval]"   # or `pip install -e .` without optional judge dependency
```

### 2. Preprocess & Split Dataset
Downloads up to `4,500` samples, cleans escapes, deduplicates, and splits `90% / 5% / 5%` (`4,050` train / `225` val / `225` test):
```bash
python datasets/preprocess.py
```

### 3. Smoke Test & QLoRA Fine-Tuning
Run a 20-step sanity check first, then full 2-epoch training (for long remote/SSH runs, execute inside `tmux`):
```bash
python training/train_lora.py --smoke-test
python training/train_lora.py
```
- **QLoRA config:** 4-bit `nf4` with double quantization, LoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05` targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- **Training config:** `max_length=1536`, `num_train_epochs=2`, effective batch size `16` (`4 × 4`), cosine LR (`2e-4`, `20` warmup steps), `load_best_model_at_end=True` on `eval_loss`.

### 4. Merge Adapter into Standalone FP16 Model
```bash
python training/merge_lora.py
```
Saves the merged model to `models/qwen2.5-1.5b-cybersec-merged/`.

### 5. Evaluate
```bash
# General-language perplexity check (Base vs. Fine-Tuned)
python evaluation/perplexity.py --model Qwen/Qwen2.5-1.5B-Instruct
python evaluation/perplexity.py --model models/qwen2.5-1.5b-cybersec-merged

# Automated response quality check -> results/quality_comparison.json
python evaluation/quality_check.py
```

*(Optional)* **Blind LLM-as-a-Judge:** create a `.env` file with `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `JUDGE_MODEL`), then run:
```bash
python evaluation/llm_judge.py
```

### 6. Interactive Inference
```bash
python inference/chat.py
```

### 7. Run Unit Tests (Offline)
Runs without GPU, Hugging Face downloads, or API keys:
```bash
python -m unittest discover -s tests -v
```

### 8. Pre-commit Hooks (Lint, Format & Tests on Commit)
```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
```

---

## Results (2-Epoch QLoRA Run)

### Training Convergence
- **Total steps:** `508` (`2` epochs, `1302s` / ~21.7 min runtime, `train_loss`: `1.43`)
- **Validation loss progression (`eval_loss`):** `1.532` (step 200) → `1.433` (step 300) → `1.384` (step 400) → `1.359` (step 500) → **`1.354`** (epoch 2)

### General Fluency & Quality Comparison

| Metric | Base (`Qwen/Qwen2.5-1.5B-Instruct`) | Fine-Tuned (`qwen2.5-1.5b-cybersec-merged`) |
| :--- | :---: | :---: |
| **WikiText-2 Perplexity** (`9,125` tokens) | `17.6124` | `17.9068` |
| **Empty Responses** (`15` test prompts) | `0 / 15` | `0 / 15` |
| **Truncated Responses** (`max_new_tokens=768`) | `3 / 15` | **`0 / 15`** |
| **Mean 5-Gram Repetition** | `0.003` | **`0.0`** |

Full base vs. fine-tuned prompt/response outputs are saved in [`results/quality_comparison.json`](results/quality_comparison.json).

### Unit Test Suite (`tests/test_pipeline.py`)

All **14 unit tests** pass offline in `0.003s` via `python -m unittest discover -s tests -v`:

| Module | Covered Behavior | Tests | Status |
| :--- | :--- | :---: | :---: |
| `datasets/preprocess.py` | `normalize_row` (standard fields, `instruction`/`output` fallback, empty-row drop, escape cleanup), `row_hash` deduplication, `write_jsonl` | `5` | Passed |
| `training/train_lora.py` | `format_messages` (with/without `system`), `tokenize_and_mask` (`-100` prompt-only masking, real assistant IDs, truncation) | `4` | Passed |
| `evaluation/quality_check.py` | `repetition_score` (short text, unique text, repeated 5-gram) | `3` | Passed |
| `evaluation/llm_judge.py` | `judge_pair` verdict parsing (`A`, `B`, `TIE`) for OpenAI & Gemini paths | `2` | Passed |

---

## Key Takeaways & Lessons Learned

1. **Data hygiene directly governs output formatting:**
   Raw dataset rows contained double-escaped `\\n\\n` sequences and a ~150-word system prompt that differed from inference. Unescaping in `datasets/preprocess.py` and unifying the system prompt eliminated literal `\n\n` output artifacts and brought test truncation down from `15/15` (at 256 tokens) to `0/15` (at 768 tokens).
2. **SFT preserved general capability and safety alignment:**
   WikiText-2 perplexity changed by only `+0.29`, indicating minimal catastrophic forgetting. On offensive test prompts (e.g., building a credential-stuffing framework), the cleaned 2-epoch model refused exploitation requests and pivoted cleanly to defensive SIEM/UEBA/MFA controls.
3. **1.5B SFT teaches style & structure, not infallible citation recall:**
   Fine-tuning clearly improved structural consistency, framework framing (NIST CSF / MITRE ATT&CK), and practical AppSec fixes (e.g., parameterized SQL queries), while occasional inaccuracies in exact RFC/NIST numbers remain a known limitation of 1.5B-parameter models trained on synthetic Q&A.
4. **Next steps for production:**
   - Ground exact standards, CVEs, and internal policies with **Retrieval-Augmented Generation (RAG)** rather than relying on parametric memory.
   - Scale to a `3B–7B+` base model and apply **DPO** preference tuning on curated pairs to reduce factual hallucinations.
   - Serve the merged FP16 model behind **vLLM** or quantize to GGUF for local deployment via **Ollama**.
