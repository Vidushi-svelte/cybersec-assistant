# Cybersec Assistant

Small LLM (`Qwen/Qwen2.5-1.5B-Instruct`) instruct fine-tuned on `Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset` using 4-bit QLoRA with assistant-only (`-100`) loss masking.

## Structure
- `configs/train_config.yaml` — Model, dataset, LoRA, and training hyperparameters.
- `datasets/preprocess.py` — Cleans, deduplicates, and splits into `train.jsonl` / `validation.jsonl` / `test.jsonl`.
- `training/train_lora.py` — QLoRA SFT with `-100` prompt masking (`--smoke-test` supported).
- `training/merge_lora.py` — Merges LoRA adapter into standalone FP16 model.
- `evaluation/` — `perplexity.py`, `quality_check.py`, `llm_judge.py`.
- `inference/chat.py` — Interactive CLI chat.
- `notebooks/kaggle_runner.ipynb` — Step-by-step Kaggle T4 runner.
