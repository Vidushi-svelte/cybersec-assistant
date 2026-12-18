"""Load, clean, deduplicate, and split cybersecurity instruction dataset into JSONL."""

import hashlib
import json
import random
import re
from pathlib import Path

import yaml

from datasets import load_dataset

DEFAULT_SYSTEM = (
    "You are a knowledgeable cybersecurity assistant. Provide clear, accurate, "
    "and well-structured technical answers."
)


def row_hash(row: dict[str, str]) -> str:
    payload = f"{row['system']}\n{row['user']}\n{row['assistant']}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def clean_escapes(text: str) -> str:
    """Fix double-escaped newlines and quotes present in some dataset rows."""
    text = re.sub(r"\\+n", "\n", text)
    text = re.sub(r'\\+"', '"', text)
    return text


def normalize_row(raw: dict) -> dict[str, str] | None:
    user = clean_escapes(str(raw.get("user") or raw.get("instruction") or "")).strip()
    assistant = clean_escapes(str(raw.get("assistant") or raw.get("output") or "")).strip()
    if not user or not assistant:
        return None
    # Use a uniform system prompt matching inference/chat.py and evaluation
    return {"system": DEFAULT_SYSTEM, "user": user, "assistant": assistant}


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    cfg = yaml.safe_load(Path("configs/train_config.yaml").read_text(encoding="utf-8"))["dataset"]
    rng = random.Random(cfg["seed"])

    print(f"Loading {cfg['name']}...")
    ds = load_dataset(cfg["name"], split="train")

    seen: set[str] = set()
    cleaned: list[dict[str, str]] = []
    for raw in ds:
        row = normalize_row(raw)
        if row is None:
            continue
        h = row_hash(row)
        if h not in seen:
            seen.add(h)
            cleaned.append(row)

    rng.shuffle(cleaned)
    max_samples = min(cfg["max_samples"], len(cleaned))
    cleaned = cleaned[:max_samples]

    n_train = int(max_samples * cfg["train_ratio"])
    n_val = int(max_samples * cfg["val_ratio"])

    train_rows = cleaned[:n_train]
    val_rows = cleaned[n_train : n_train + n_val]
    test_rows = cleaned[n_train + n_val :]

    out_dir = Path("datasets")
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "validation.jsonl", val_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)

    print(f"Saved -> train: {len(train_rows)}, val: {len(val_rows)}, test: {len(test_rows)}")


if __name__ == "__main__":
    main()
