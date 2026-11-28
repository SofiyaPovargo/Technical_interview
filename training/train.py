"""QLoRA fine-tuning of Qwen2.5-1.5B-Instruct with Unsloth on Google Colab (T4).

Install on Colab:
    pip install -q unsloth
    pip install -q --upgrade --no-cache-dir unsloth unsloth_zoo
    pip install -q trl peft transformers datasets accelerate bitsandbytes

Usage:
    export HF_TOKEN=hf_...
    python train.py \
        --train prepared/train.jsonl --val prepared/val.jsonl \
        --output-dir outputs/qwen2.5-1.5b-interviewer \
        --hub-repo <login>/qwen2.5-1.5b-ds-interviewer-lora --push-to-hub

Resumable: pass --resume-from-checkpoint outputs/.../checkpoint-XXX.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/run"))
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--hub-repo", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--save-merged", action="store_true")
    parser.add_argument("--merged-repo", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    hf_token = os.environ.get("HF_TOKEN")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    def formatting_prompts_func(examples: dict) -> dict:
        conversations = examples["messages"]
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in conversations
        ]
        return {"text": texts}

    train_ds = load_dataset("json", data_files=str(args.train), split="train")
    train_ds = train_ds.map(formatting_prompts_func, batched=True)
    eval_ds = None
    if args.val is not None:
        eval_ds = load_dataset("json", data_files=str(args.val), split="train")
        eval_ds = eval_ds.map(formatting_prompts_func, batched=True)

    use_bf16 = is_bfloat16_supported()
    fields = set(getattr(SFTConfig, "__dataclass_fields__", {}))

    def pick(candidates: list[str], value, target: dict) -> str | None:
        for name in candidates:
            if name in fields:
                target[name] = value
                return name
        return None

    config_kwargs: dict = {
        "output_dir": str(args.output_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": max(1, args.batch_size),
        "gradient_accumulation_steps": args.grad_accum,
        "warmup_ratio": 0.03,
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "logging_steps": 10,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "seed": args.seed,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_total_limit": 2,
        "report_to": "none",
        "push_to_hub": args.push_to_hub,
        "hub_model_id": args.hub_repo,
        "hub_token": hf_token if args.push_to_hub else None,
    }
    pick(["max_seq_length", "max_length"], args.max_seq_len, config_kwargs)
    text_field = pick(["dataset_text_field"], "text", config_kwargs)
    pick(
        ["eval_strategy", "evaluation_strategy"],
        "steps" if eval_ds is not None else "no",
        config_kwargs,
    )
    config = SFTConfig(**config_kwargs)

    trainer_kwargs = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "args": config,
    }
    if text_field is None:
        trainer_kwargs["dataset_text_field"] = "text"
    try:
        trainer = SFTTrainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = SFTTrainer(tokenizer=tokenizer, **trainer_kwargs)

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    if args.push_to_hub and args.hub_repo:
        model.push_to_hub(args.hub_repo, token=hf_token)
        tokenizer.push_to_hub(args.hub_repo, token=hf_token)
        print(f"adapter pushed to https://huggingface.co/{args.hub_repo}")

    if args.save_merged:
        merged_dir = args.output_dir / "merged"
        model.save_pretrained_merged(
            str(merged_dir), tokenizer, save_method="merged_16bit"
        )
        print(f"merged model saved to {merged_dir}")
        if args.push_to_hub and args.merged_repo:
            model.push_to_hub_merged(
                args.merged_repo, tokenizer, save_method="merged_16bit", token=hf_token
            )
            print(f"merged model pushed to https://huggingface.co/{args.merged_repo}")

    metrics = trainer.evaluate()
    print("eval metrics:", metrics)


if __name__ == "__main__":
    main()
