from __future__ import annotations

import threading
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from technical_interview_model.config import get_settings

_load_lock = threading.Lock()
_generate_lock = threading.Lock()
_cached: tuple[Any, Any, str] | None = None


def pick_device(requested: str) -> str:
    if requested and requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_model(repo: str, dtype: torch.dtype, token: str | None) -> Any:
    try:
        return AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, token=token)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            repo, torch_dtype=dtype, token=token
        )


def get_interviewer() -> tuple[Any, Any, str]:
    global _cached
    if _cached is not None:
        return _cached
    with _load_lock:
        if _cached is None:
            settings = get_settings()
            device = pick_device(settings.llm_device)
            dtype = torch.float16 if device in {"mps", "cuda"} else torch.float32
            token = settings.hf_token or None
            tokenizer = AutoTokenizer.from_pretrained(
                settings.llm_model_repo, token=token
            )
            model = _load_model(settings.llm_model_repo, dtype, token).to(device)
            model.eval()
            _cached = (model, tokenizer, device)
    return _cached


def is_loaded() -> bool:
    return _cached is not None


def generate_reply(messages: list[dict[str, str]]) -> str:
    settings = get_settings()
    model, tokenizer, device = get_interviewer()
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with _generate_lock, torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=settings.llm_max_new_tokens,
            do_sample=settings.llm_temperature > 0,
            temperature=settings.llm_temperature,
            top_p=settings.llm_top_p,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return clean_reply(text)


def clean_reply(text: str) -> str:
    cleaned = text.replace("[CANDIDATE]", " ").replace("[SYSTEM]", " ")
    cleaned = " ".join(cleaned.split())
    for prefix in ("Интервьюер:", "Interviewer:", "Ассистент:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    return cleaned
