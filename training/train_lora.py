"""QLoRA SFT training script with assistant-only (-100) loss masking."""

import argparse
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from datasets import load_dataset


def format_messages(example: dict) -> list[dict[str, str]]:
    msgs = []
    if example.get("system"):
        msgs.append({"role": "system", "content": example["system"]})
    msgs.append({"role": "user", "content": example["user"]})
    msgs.append({"role": "assistant", "content": example["assistant"]})
    return msgs


def tokenize_and_mask(example: dict, tokenizer, max_length: int) -> dict:
    messages = format_messages(example)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )

    full_tok = tokenizer(
        full_text, truncation=True, max_length=max_length, add_special_tokens=False
    )
    prompt_tok = tokenizer(
        prompt_text, truncation=True, max_length=max_length, add_special_tokens=False
    )

    input_ids = full_tok["input_ids"]
    prompt_len = min(len(prompt_tok["input_ids"]), len(input_ids))
    # Mask prompt tokens with -100 so loss is computed only on assistant tokens
    labels = [-100] * prompt_len + input_ids[prompt_len:]

    return {
        "input_ids": input_ids,
        "attention_mask": full_tok["attention_mask"],
        "labels": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run 20 steps to verify pipeline")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/train_config.yaml").read_text(encoding="utf-8"))
    m_cfg, l_cfg, t_cfg = cfg["model"], cfg["lora"], cfg["training"]

    tokenizer = AutoTokenizer.from_pretrained(m_cfg["base_model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset(
        "json",
        data_files={"train": "datasets/train.jsonl", "validation": "datasets/validation.jsonl"},
    )
    tokenized_ds = raw_ds.map(
        lambda ex: tokenize_and_mask(ex, tokenizer, m_cfg["max_length"]),
        remove_columns=raw_ds["train"].column_names,
    )
    # Drop examples where truncation removed all assistant tokens
    tokenized_ds = tokenized_ds.filter(lambda ex: any(lbl != -100 for lbl in ex["labels"]))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit QLoRA training.")

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        m_cfg["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_config = LoraConfig(
        r=l_cfg["r"],
        lora_alpha=l_cfg["lora_alpha"],
        lora_dropout=l_cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=l_cfg["target_modules"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    output_dir = f"{t_cfg['output_dir']}-smoke" if args.smoke_test else t_cfg["output_dir"]
    train_kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=t_cfg["warmup_steps"],
        logging_steps=t_cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=10 if args.smoke_test else t_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=10 if args.smoke_test else t_cfg["save_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=t_cfg["seed"],
    )
    if args.smoke_test:
        train_kwargs["max_steps"] = 20

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**train_kwargs),
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to {output_dir}")


if __name__ == "__main__":
    main()
