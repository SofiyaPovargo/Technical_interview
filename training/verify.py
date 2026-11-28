"""Check whether the interviewer model actually learned something.

Compares the base model with the base + LoRA adapter on the validation split:
  * mean loss / perplexity on the final interviewer turn (lower = better);
  * side-by-side generations on a few held-out prompts;
  * simple style checks (one question mark, no leaked "[CANDIDATE]" marker).

Usage (Colab):
    python verify.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --adapter /content/outputs/qwen15-interviewer \
        --val /content/prepared/val.jsonl \
        --n 40 --samples 3

Also pass --merged <repo-or-path> to evaluate a merged model instead of an adapter.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def from_pretrained_kwargs(dtype: torch.dtype) -> dict:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    key = "dtype" if major >= 5 else "torch_dtype"
    return {key: dtype}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(repo: str, device: str, token: str | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(repo, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo, token=token, **from_pretrained_kwargs(dtype)
    ).to(device)
    model.eval()
    return model, tokenizer


def read_jsonl(path: Path, limit: int) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if len(rows) >= limit:
                break
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assistant_start(text: str, tokenizer) -> int:
    marker = text.rfind("<|im_start|>assistant")
    if marker == -1:
        return 0
    prefix = text[:marker]
    return len(tokenizer(prefix, add_special_tokens=False).input_ids)


@torch.no_grad()
def mean_loss(model, tokenizer, rows: list[dict], device: str, max_len: int) -> float:
    losses: list[float] = []
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False
        )
        start = assistant_start(text, tokenizer)
        encoded = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_len,
            add_special_tokens=False,
        )
        input_ids = encoded.input_ids.to(device)
        labels = input_ids.clone()
        labels[:, :start] = -100
        if (labels != -100).sum().item() == 0:
            continue
        output = model(
            input_ids=input_ids,
            attention_mask=encoded.attention_mask.to(device),
            labels=labels,
        )
        losses.append(float(output.loss))
    return sum(losses) / len(losses) if losses else float("nan")


@torch.no_grad()
def generate(model, tokenizer, messages: list[dict], device: str, max_new: int) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    return " ".join(text.replace("[CANDIDATE]", " ").split())


def style(reply: str) -> dict:
    return {
        "question_marks": reply.count("?"),
        "has_candidate_marker": "[CANDIDATE]" in reply,
        "chars": len(reply),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--merged", default=None)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--max-new", type=int, default=160)
    args = parser.parse_args()

    import os

    token = os.environ.get("HF_TOKEN")
    device = pick_device()
    rows = read_jsonl(args.val, args.n)
    print(f"device={device}, val examples={len(rows)}")

    model, tokenizer = load_model(args.model, device, token)
    base_loss = mean_loss(model, tokenizer, rows, device, args.max_len)
    print(f"BASE  loss={base_loss:.4f}  perplexity={math.exp(base_loss):.2f}")

    base_samples = [
        generate(model, tokenizer, row["messages"][:-1], device, args.max_new)
        for row in rows[: args.samples]
    ]

    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, token=token).to(device)
        model.eval()
    elif args.merged:
        model, tokenizer = load_model(args.merged, device, token)

    ft_loss = mean_loss(model, tokenizer, rows, device, args.max_len)
    print(f"FINE  loss={ft_loss:.4f}  perplexity={math.exp(ft_loss):.2f}")
    print(f"delta loss = {ft_loss - base_loss:+.4f} (negative = better)")

    print("\n=== side-by-side generations ===")
    for index, row in enumerate(rows[: args.samples]):
        reference = row["messages"][-1]["content"]
        fine = generate(model, tokenizer, row["messages"][:-1], device, args.max_new)
        print(f"\n[{index}] REFERENCE: {reference[:200]}")
        print(f"[{index}] BASE     : {base_samples[index][:200]}")
        print(f"[{index}] FINE     : {fine[:200]}")
        print(f"     fine style: {style(fine)}")


if __name__ == "__main__":
    main()
