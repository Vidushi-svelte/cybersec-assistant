"""Automated quality check: empty responses, truncation, and 5-gram repetition."""

import gc
import json
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def repetition_score(text: str, n: int = 5) -> float:
    words = text.lower().split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def evaluate_model(model_path: str, test_rows: list[dict], max_new_tokens: int = 768) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    results = []
    empty_count = 0
    truncated_count = 0
    rep_scores = []

    for row in tqdm(test_rows, desc=f"Quality ({model_path})"):
        msgs = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["user"]},
        ]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if not answer:
            empty_count += 1
        if len(gen_ids) >= max_new_tokens:
            truncated_count += 1
        rep = repetition_score(answer)
        rep_scores.append(rep)
        results.append({"question": row["user"], "answer": answer, "repetition": round(rep, 4)})

    return {
        "model": model_path,
        "num_prompts": len(test_rows),
        "empty_responses": empty_count,
        "truncated_responses": truncated_count,
        "mean_repetition_score": round(sum(rep_scores) / len(rep_scores), 4),
        "samples": results,
    }


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train_config.yaml").read_text(encoding="utf-8"))
    test_rows = [
        json.loads(line)
        for line in Path("datasets/test.jsonl").read_text(encoding="utf-8").splitlines()[:15]
    ]

    base_res = evaluate_model(cfg["model"]["base_model"], test_rows)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    ft_res = evaluate_model(cfg["training"]["merged_dir"], test_rows)

    Path("results").mkdir(exist_ok=True)
    out_path = Path("results/quality_comparison.json")
    out_path.write_text(
        json.dumps({"base": base_res, "finetuned": ft_res}, indent=2), encoding="utf-8"
    )
    print(f"Saved quality comparison to {out_path}")


if __name__ == "__main__":
    main()
