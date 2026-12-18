"""Unit tests for the cybersec-assistant pipeline (runs offline without GPU or API keys)."""

import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_stub_modules() -> dict[str, types.ModuleType]:
    """Create lightweight module stubs for heavy ML/API dependencies."""
    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"

    yaml_mod = types.ModuleType("yaml")
    yaml_mod.safe_load = lambda *_args, **_kwargs: {}

    datasets_mod = types.ModuleType("datasets")
    datasets_mod.load_dataset = lambda *_args, **_kwargs: None

    peft_mod = types.ModuleType("peft")
    for name in ("LoraConfig", "PeftModel", "get_peft_model", "prepare_model_for_kbit_training"):
        setattr(peft_mod, name, mock.MagicMock(name=name))

    transformers_mod = types.ModuleType("transformers")
    for name in (
        "AutoModelForCausalLM",
        "AutoTokenizer",
        "BitsAndBytesConfig",
        "DataCollatorForSeq2Seq",
        "Trainer",
        "TrainingArguments",
    ):
        setattr(transformers_mod, name, mock.MagicMock(name=name))

    openai_mod = types.ModuleType("openai")
    openai_mod.OpenAI = mock.MagicMock(name="OpenAI")
    openai_mod.RateLimitError = type("RateLimitError", (Exception,), {})

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda iterable, **_kwargs: iterable

    return {
        "torch": torch_mod,
        "yaml": yaml_mod,
        "datasets": datasets_mod,
        "peft": peft_mod,
        "transformers": transformers_mod,
        "openai": openai_mod,
        "tqdm": tqdm_mod,
    }


def _load_script(module_name: str, rel_path: str) -> types.ModuleType:
    """Load a project script by path with heavy third-party dependencies stubbed."""
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, _make_stub_modules()):
        spec.loader.exec_module(module)
    return module


preprocess = _load_script("cybersec_preprocess", "datasets/preprocess.py")
train_lora = _load_script("cybersec_train_lora", "training/train_lora.py")
quality_check = _load_script("cybersec_quality_check", "evaluation/quality_check.py")
llm_judge = _load_script("cybersec_llm_judge", "evaluation/llm_judge.py")


class _FakeTokenizer:
    """Deterministic whitespace tokenizer mimicking apply_chat_template and __call__."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def _encode_word(self, word: str) -> int:
        if word not in self._vocab:
            self._vocab[word] = len(self._vocab) + 10
        return self._vocab[word]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        parts = [f"<{m['role']}> {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 1024,
        add_special_tokens: bool = False,
    ) -> dict[str, list[int]]:
        assert not add_special_tokens
        ids = [self._encode_word(tok) for tok in text.split()]
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class TestPreprocess(unittest.TestCase):
    """Tests for datasets/preprocess.py."""

    def test_normalize_row_standard_fields_and_escape_cleanup(self) -> None:
        raw = {
            "system": "Custom system prompt",
            "user": "Explain SQLi\\n\\nwith \\\"examples\\\".",
            "assistant": "Use parameterized\\\\n\\\\nqueries.",
        }
        row = preprocess.normalize_row(raw)
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["system"], preprocess.DEFAULT_SYSTEM)
        self.assertEqual(row["user"], 'Explain SQLi\n\nwith "examples".')
        self.assertEqual(row["assistant"], "Use parameterized\n\nqueries.")

    def test_normalize_row_instruction_output_fallback(self) -> None:
        raw = {"instruction": "  What is CSRF?  ", "output": "  Cross-Site Request Forgery. "}
        row = preprocess.normalize_row(raw)
        self.assertEqual(
            row,
            {
                "system": preprocess.DEFAULT_SYSTEM,
                "user": "What is CSRF?",
                "assistant": "Cross-Site Request Forgery.",
            },
        )

    def test_normalize_row_drops_empty_rows(self) -> None:
        self.assertIsNone(preprocess.normalize_row({"user": "", "assistant": "Valid"}))
        self.assertIsNone(preprocess.normalize_row({"user": "   ", "assistant": "Valid"}))
        self.assertIsNone(preprocess.normalize_row({"user": "Valid", "assistant": "   "}))
        self.assertIsNone(preprocess.normalize_row({}))

    def test_row_hash_deduplication(self) -> None:
        row_a = {"system": "sys", "user": "q1", "assistant": "a1"}
        row_b = {"system": "sys", "user": "q1", "assistant": "a1"}
        row_c = {"system": "sys", "user": "q1", "assistant": "a2"}
        self.assertEqual(preprocess.row_hash(row_a), preprocess.row_hash(row_b))
        self.assertNotEqual(preprocess.row_hash(row_a), preprocess.row_hash(row_c))

        rows = [row_a, row_b, row_c]
        seen: set[str] = set()
        deduped = []
        for row in rows:
            h = preprocess.row_hash(row)
            if h not in seen:
                seen.add(h)
                deduped.append(row)
        self.assertEqual(len(deduped), 2)

    def test_write_jsonl(self) -> None:
        rows = [
            {"system": "s", "user": "u1", "assistant": "a1"},
            {"system": "s", "user": "u2", "assistant": "a2"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "out.jsonl"
            preprocess.write_jsonl(out_path, rows)
            lines = out_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual([json.loads(line) for line in lines], rows)


class TestTrainLora(unittest.TestCase):
    """Tests for training/train_lora.py."""

    def test_format_messages_with_system(self) -> None:
        msgs = train_lora.format_messages({"system": "Sys", "user": "Hi", "assistant": "Hello"})
        self.assertEqual(
            msgs,
            [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ],
        )

    def test_format_messages_without_system(self) -> None:
        msgs = train_lora.format_messages({"user": "Hi", "assistant": "Hello"})
        self.assertEqual(
            msgs,
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ],
        )

    def test_tokenize_and_mask_masks_prompt_only(self) -> None:
        tok = _FakeTokenizer()
        example = {"system": "sys", "user": "what is xss", "assistant": "cross site scripting"}
        res = train_lora.tokenize_and_mask(example, tok, max_length=64)

        input_ids = res["input_ids"]
        labels = res["labels"]
        self.assertEqual(len(input_ids), len(res["attention_mask"]))
        self.assertEqual(len(input_ids), len(labels))

        # Prompt tokens: "<system> sys <user> what is xss <assistant>" -> 7 tokens
        # Assistant tokens: "cross site scripting" -> 3 tokens
        self.assertEqual(len(input_ids), 10)
        self.assertEqual(labels[:7], [-100] * 7)
        self.assertEqual(labels[7:], input_ids[7:])
        self.assertTrue(all(lbl != -100 for lbl in labels[7:]))

    def test_tokenize_and_mask_truncation(self) -> None:
        tok = _FakeTokenizer()
        example = {
            "system": "sys",
            "user": "explain sql injection",
            "assistant": "use parameterized queries always",
        }
        # Prompt is 7 tokens; max_length=9 keeps 2 assistant tokens
        partial = train_lora.tokenize_and_mask(example, tok, max_length=9)
        self.assertEqual(len(partial["input_ids"]), 9)
        self.assertEqual(partial["labels"][:7], [-100] * 7)
        self.assertEqual(partial["labels"][7:], partial["input_ids"][7:])

        # max_length=5 truncates inside prompt, so every label is -100
        prompt_only = train_lora.tokenize_and_mask(example, tok, max_length=5)
        self.assertEqual(len(prompt_only["input_ids"]), 5)
        self.assertEqual(prompt_only["labels"], [-100] * 5)


class TestQualityCheck(unittest.TestCase):
    """Tests for evaluation/quality_check.py."""

    def test_repetition_score_short_text(self) -> None:
        self.assertEqual(quality_check.repetition_score("too short text"), 0.0)
        self.assertEqual(quality_check.repetition_score(""), 0.0)

    def test_repetition_score_unique_text(self) -> None:
        text = "one two three four five six seven eight nine ten"
        self.assertEqual(quality_check.repetition_score(text), 0.0)

    def test_repetition_score_repeated_five_gram(self) -> None:
        text = "use parameterized queries in sql use parameterized queries in sql"
        # 10 words -> 6 five-grams, with ("use", "parameterized", "queries", "in", "sql") repeated once
        score = quality_check.repetition_score(text)
        self.assertAlmostEqual(score, 1.0 - (5 / 6))
        self.assertGreater(score, 0.0)


class TestLlmJudge(unittest.TestCase):
    """Tests for evaluation/llm_judge.py."""

    @staticmethod
    def _mock_openai_client(reply_text: str) -> mock.MagicMock:
        msg = types.SimpleNamespace(content=reply_text)
        resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
        client = mock.MagicMock()
        client.chat.completions.create.return_value = resp
        return client

    def test_judge_pair_verdict_parsing_openai(self) -> None:
        for raw, expected in [
            ("A", "A"),
            (" a ", "A"),
            ("B.", "B"),
            ("TIE", "TIE"),
            ("unexpected", "TIE"),
            ("", "TIE"),
        ]:
            with self.subTest(raw=raw):
                client = self._mock_openai_client(raw)
                verdict = llm_judge.judge_pair(
                    client=client,
                    api_key="test-key",
                    base_url=None,
                    judge_model="gpt-4o-mini",
                    q="What is TLS?",
                    a="Answer 1",
                    b="Answer 2",
                )
                self.assertEqual(verdict, expected)

    def test_judge_pair_verdict_parsing_gemini(self) -> None:
        for raw, expected in [("A", "A"), ("B", "B"), ("TIE", "TIE")]:
            with self.subTest(raw=raw):
                body = json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"text": "thinking...", "thought": True},
                                        {"text": raw},
                                    ]
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
                fake_resp = mock.MagicMock()
                fake_resp.__enter__.return_value = io.BytesIO(body)
                fake_resp.__exit__.return_value = False

                with mock.patch.object(llm_judge.urllib.request, "urlopen", return_value=fake_resp):
                    verdict = llm_judge.judge_pair(
                        client=None,
                        api_key="test-key",
                        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                        judge_model="gemini-3.5-flash-lite",
                        q="What is TLS?",
                        a="Answer 1",
                        b="Answer 2",
                    )
                self.assertEqual(verdict, expected)


if __name__ == "__main__":
    unittest.main()
