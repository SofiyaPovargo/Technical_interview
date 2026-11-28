from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from technical_interview_model.config import get_settings
from technical_interview_model.speech.audio import SAMPLE_RATE, decode_to_16k_mono


@lru_cache
def get_vad_model() -> Any:
    return load_silero_vad()


def load_audio_16k(path: str | Path) -> torch.Tensor:
    audio = decode_to_16k_mono(path)
    return torch.from_numpy(audio)


def speech_timestamps(path: str | Path) -> list[dict]:
    settings = get_settings()
    model = get_vad_model()
    if hasattr(model, "reset_states"):
        model.reset_states()
    audio = load_audio_16k(path)
    return get_speech_timestamps(
        audio,
        model,
        threshold=settings.vad_threshold,
        sampling_rate=SAMPLE_RATE,
        min_speech_duration_ms=settings.vad_min_speech_ms,
        min_silence_duration_ms=settings.vad_min_silence_ms,
        return_seconds=True,
    )


def speech_duration_sec(path: str | Path) -> float:
    stamps = speech_timestamps(path)
    return sum(float(item["end"]) - float(item["start"]) for item in stamps)


def has_speech(path: str | Path, min_sec: float = 0.3) -> bool:
    return speech_duration_sec(path) >= min_sec
