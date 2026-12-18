"""Blind, double-pass, position-swapped LLM-as-a-Judge comparing Base vs. Fine-Tuned."""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from openai import OpenAI, RateLimitError
from tqdm import tqdm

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


def parse_verdict(raw_text: str) -> str:
    verdict = raw_text.strip().upper()
    if verdict.startswith("A"):
        return "A"
    if verdict.startswith("B"):
        return "B"
    return "TIE"


def judge_pair_gemini(api_key: str, judge_model: str, prompt: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{judge_model}:generateContent?key={urllib.parse.quote(api_key)}"
    )
    gen_cfg: dict = {"temperature": 0.0, "maxOutputTokens": 2048}
    if judge_model.startswith(("gemini-3", "gemini-4")):
        gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}

    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
    ).encode("utf-8")

    for attempt in range(5):
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            err_text = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                wait_s = 15 * (attempt + 1)
                print(f"API HTTP {e.code}, waiting {wait_s}s before retry...", flush=True)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"Gemini API HTTP {e.code}: {err_text}") from None
        except (TimeoutError, urllib.error.URLError) as e:
            if attempt == 4:
                raise
            wait_s = 10 * (attempt + 1)
            print(f"Request timeout/network error ({e}), retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)

    parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return parse_verdict(text)


def judge_pair(
    client: OpenAI | None,
    api_key: str,
    base_url: str | None,
    judge_model: str,
    q: str,
    a: str,
    b: str,
) -> str:
    prompt = JUDGE_PROMPT.format(question=q, answer_a=a, answer_b=b)
    if (base_url and "generativelanguage.googleapis.com" in base_url) or judge_model.startswith(
        "gemini"
    ):
        return judge_pair_gemini(api_key, judge_model, prompt)

    assert client is not None
    kwargs: dict = dict(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=2048,
    )
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(**kwargs)
            break
        except RateLimitError:
            if attempt == 4:
                raise
            wait_s = 15 * (attempt + 1)
            print(f"Rate limited, waiting {wait_s}s before retry...")
            time.sleep(wait_s)

    return parse_verdict(resp.choices[0].message.content or "")


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding existing env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set OPENAI_API_KEY (or compatible endpoint) before running llm_judge.py"
        )

    base_url = os.environ.get("OPENAI_BASE_URL")
    judge_model = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
    use_gemini = (
        base_url and "generativelanguage.googleapis.com" in base_url
    ) or judge_model.startswith("gemini")
    client = None if use_gemini else OpenAI(api_key=api_key, base_url=base_url)

    data = json.loads(Path("results/quality_comparison.json").read_text(encoding="utf-8"))
    base_samples = data["base"]["samples"]
    ft_samples = data["finetuned"]["samples"]

    wins = {"finetuned": 0, "base": 0, "tie": 0, "uncertain": 0}
    for b_row, f_row in tqdm(list(zip(base_samples, ft_samples)), desc=f"Judging ({judge_model})"):
        q = b_row["question"]
        # Pass 1: A = Base, B = Fine-Tuned
        p1 = judge_pair(client, api_key, base_url, judge_model, q, b_row["answer"], f_row["answer"])
        # Pass 2: A = Fine-Tuned, B = Base (position swap to remove bias)
        p2 = judge_pair(client, api_key, base_url, judge_model, q, f_row["answer"], b_row["answer"])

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
