"""Merge trained LoRA adapter into a standalone FP16 model."""

from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train_config.yaml").read_text(encoding="utf-8"))
    base_path = cfg["model"]["base_model"]
    adapter_path = cfg["training"]["output_dir"]
    merged_path = cfg["training"]["merged_dir"]

    print(f"Merging {adapter_path} into {base_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    merged = model.merge_and_unload()

    merged.save_pretrained(merged_path, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    tokenizer.save_pretrained(merged_path)
    print(f"Saved merged model to {merged_path}")


if __name__ == "__main__":
    main()
