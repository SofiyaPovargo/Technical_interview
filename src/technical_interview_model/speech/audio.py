from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def _resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    duration = len(samples) / src_rate
    target_len = round(duration * dst_rate)
    if target_len <= 0:
        return samples
    src_index = np.linspace(0.0, len(samples) - 1, target_len)
    return np.interp(src_index, np.arange(len(samples)), samples).astype(np.float32)


def decode_to_16k_mono(path: str | Path) -> np.ndarray:
    """Decode any audio file (wav/webm/ogg/...) to 16 kHz mono float32.

    Uses ffmpeg when available; falls back to soundfile (wav/flac) + linear
    resampling. This avoids a PyAV version incompatibility inside
    faster-whisper's own decoder.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg,
            "-nostdin",
            "-i",
            str(path),
            "-vn",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-loglevel",
            "error",
            "-",
        ]
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode != 0:
            message = result.stderr.decode("utf-8", "ignore")[:300]
            raise ValueError(f"ffmpeg failed to decode {path}: {message}")
        audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32)
        return audio / 32768.0

    import soundfile as sf

    data, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    return _resample_linear(np.asarray(data, dtype=np.float32), rate, SAMPLE_RATE)
