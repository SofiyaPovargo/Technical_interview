from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf
import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline
from pyannote.core import Annotation
from tqdm import tqdm

load_dotenv()

AUDIO_DIR = Path("data/raw/audio")
OUTPUT_DIR = Path("data/interim/diarization")

MODEL_NAME = "pyannote/speaker-diarization-3.1"


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_waveform(audio_path: Path) -> dict:
    waveform, sample_rate = sf.read(str(audio_path), dtype="float32")
    tensor = torch.from_numpy(waveform).unsqueeze(0)
    return {"waveform": tensor, "sample_rate": sample_rate}


def to_segments(annotation: Annotation) -> list[dict]:
    segments = []

    for item in annotation.itertracks(yield_label=True):
        speech_turn = item[0]
        track_name = item[1]
        label = item[2] if len(item) > 2 else None
        speaker = label or track_name

        segments.append(
            {
                "start": round(speech_turn.start, 3),
                "end": round(speech_turn.end, 3),
                "speaker": speaker,
            }
        )

    return segments


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Device: {device}")

    pipeline = Pipeline.from_pretrained(MODEL_NAME, token=True)

    if pipeline is None:
        raise RuntimeError(f"Failed to load pipeline: {MODEL_NAME}")

    pipeline.to(torch.device(device))

    audio_files = sorted(AUDIO_DIR.glob("*.wav"))

    for audio_path in tqdm(audio_files, desc="Diarizing audio"):
        output_path = OUTPUT_DIR / f"{audio_path.stem}.json"

        if output_path.exists():
            continue

        file = load_waveform(audio_path)
        diarization = pipeline(file)

        if not isinstance(diarization, Annotation):
            speaker_data = getattr(diarization, "speaker_diarization", None)
            if speaker_data is not None:
                diarization = speaker_data
            else:
                raise TypeError("Diarization pipeline did not return an Annotation.")

        if not isinstance(diarization, Annotation):
            raise TypeError("Diarization pipeline did not return an Annotation.")

        segments = to_segments(diarization)

        output_path.write_text(
            json.dumps(
                {"video_id": audio_path.stem, "segments": segments},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
