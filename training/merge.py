"""Merge a trained LoRA adapter into the base model and optionally push to HF Hub.

Run on Colab (or any machine with transformers+peft+torch):

    python merge.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --adapter <login>/qwen2.5-1.5b-ds-interviewer-lora \
        --output-dir merged \
        --push-repo <login>/qwen2.5-1.5b-ds-interviewer-merged

The app (``technical_interview_model``) expects a *merged* model, so it does
not need ``peft`` at inference time.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def from_pretrained_kwargs(dtype: str) -> dict:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    key = "dtype" if major >= 5 else "torch_dtype"
    return {key: dtype}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("merged"))
    parser.add_argument("--push-repo", default=None)
    parser.add_argument("--dtype", default="float16")
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=token)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, token=token, **from_pretrained_kwargs(args.dtype)
    )
    model = PeftModel.from_pretrained(base, args.adapter, token=token)
    model = model.merge_and_unload()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"merged model saved to {args.output_dir}")

    if args.push_repo:
        model.push_to_hub(args.push_repo, token=token)
        tokenizer.push_to_hub(args.push_repo, token=token)
        print(f"pushed to https://huggingface.co/{args.push_repo}")


if __name__ == "__main__":
    main()
