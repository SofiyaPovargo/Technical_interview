from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from faster_whisper import WhisperModel

from technical_interview_model.config import get_settings
from technical_interview_model.speech.audio import decode_to_16k_mono


@lru_cache
def get_asr_model() -> WhisperModel:
    settings = get_settings()
    return WhisperModel(
        settings.asr_model_size,
        device=settings.asr_device,
        compute_type=settings.asr_compute_type,
        use_auth_token=settings.hf_token or False,
    )


def transcribe(path: str | Path, language: str | None = None) -> str:
    settings = get_settings()
    model = get_asr_model()
    audio = decode_to_16k_mono(path)
    segments, _info = model.transcribe(
        audio,
        language=language or settings.asr_language,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return " ".join(text.split())
