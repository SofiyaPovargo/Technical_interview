"""Quick generation check for the fine-tuned interviewer (base + optional adapter).

Examples:
    python infer.py --model Qwen/Qwen2.5-1.5B-Instruct
    python infer.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/run
    python infer.py --model <login>/qwen2.5-1.5b-ds-interviewer-merged
"""

from __future__ import annotations

import argparse

SYSTEM = (
    "Ты — технический интервьюер. Задавай один вопрос за раз. "
    "Не раскрывай ответ. Используй retrieved context только для выбора "
    "вопроса и follow-up. Будь доброжелателен, но требователен.\n\n"
    "Параметры интервью: позиция — Data Scientist (middle); "
    "темы — classic_ml, statistics_probability; длительность — 60 минут."
)


def from_pretrained_kwargs(dtype: str) -> dict:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    key = "dtype" if major >= 5 else "torch_dtype"
    return {key: dtype}


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--candidate", default="Привет! Готов начать интервью.")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device()
    dtype = "float16" if device in {"mps", "cuda"} else "float32"
    kwargs = from_pretrained_kwargs(dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).to(device)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"[CANDIDATE] {args.candidate}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.temperature > 0,
        temperature=args.temperature,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("INTERVIEWER:", text.strip())


if __name__ == "__main__":
    main()
