"""Compute token-level perplexity on WikiText-2 for any Hugging Face causal LM."""

import argparse
import math

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import load_dataset


def compute_perplexity(model_path: str, num_samples: int = 64, max_length: int = 512) -> float:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 100][:num_samples]

    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in tqdm(texts, desc=f"Perplexity ({model_path})"):
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(
                model.device
            )
            input_ids = enc["input_ids"]
            if input_ids.shape[1] < 2:
                continue
            outputs = model(input_ids=input_ids, labels=input_ids)
            n_tokens = input_ids.shape[1] - 1
            total_nll += outputs.loss.item() * n_tokens
            total_tokens += n_tokens

    ppl = math.exp(total_nll / total_tokens)
    print(f"Model: {model_path} | Tokens: {total_tokens} | Perplexity: {ppl:.4f}")
    return ppl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model path or HF hub ID")
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()
    compute_perplexity(args.model, num_samples=args.samples)


if __name__ == "__main__":
    main()
