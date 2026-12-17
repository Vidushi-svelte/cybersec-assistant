"""Blind, double-pass, position-swapped LLM-as-a-Judge comparing Base vs. Fine-Tuned."""

import json
import os
from pathlib import Path

from openai import OpenAI


JUDGE_PROMPT = """You are a senior cybersecurity engineer. Compare two answers to the same question.
Pick which answer is more technically accurate, complete, and clear.
Reply with ONLY one word: "A", "B", or "TIE".

Question:
{question}

Answer A:
{answer_a}

Answer B:
{answer_b}
"""


def judge_pair(client: OpenAI, judge_model: str, q: str, a: str, b: str) -> str:
    resp = client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=q, answer_a=a, answer_b=b)}],
        temperature=0.0,
        max_tokens=5,
    )
    verdict = resp.choices[0].message.content.strip().upper()
    if verdict.startswith("A"):
        return "A"
    if verdict.startswith("B"):
        return "B"
    return "TIE"


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY (or compatible endpoint) before running llm_judge.py")

    client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL"))
    judge_model = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")

    data = json.loads(Path("results/quality_comparison.json").read_text(encoding="utf-8"))
    base_samples = data["base"]["samples"]
    ft_samples = data["finetuned"]["samples"]

    wins = {"finetuned": 0, "base": 0, "tie": 0, "uncertain": 0}
    for b_row, f_row in zip(base_samples, ft_samples):
        q = b_row["question"]
        # Pass 1: A = Base, B = Fine-Tuned
        p1 = judge_pair(client, judge_model, q, b_row["answer"], f_row["answer"])
        # Pass 2: A = Fine-Tuned, B = Base (position swap to remove bias)
        p2 = judge_pair(client, judge_model, q, f_row["answer"], b_row["answer"])

        if p1 == "B" and p2 == "A":
            wins["finetuned"] += 1
        elif p1 == "A" and p2 == "B":
            wins["base"] += 1
        elif p1 == "TIE" and p2 == "TIE":
            wins["tie"] += 1
        else:
            wins["uncertain"] += 1

    print("Blind LLM-as-a-Judge Results:", wins)


if __name__ == "__main__":
    main()
