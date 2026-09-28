from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

DIARIZATION_DIR = Path("data/interim/diarization")
TRANSCRIPT_DIR = Path("data/raw/transcripts")
OUTPUT_DIR = Path("data/interim/speaker_turns")

MIN_TEXT_CHARS = 25
MAX_GAP_SECONDS = 1.5


def merge_segments(segments: list[dict]) -> list[dict]:
    turns: list[dict] = []

    for segment in sorted(segments, key=lambda s: (s["speaker"], s["start"])):
        speaker = segment["speaker"]
        start = float(segment["start"])
        end = float(segment["end"])

        if (
            turns
            and turns[-1]["speaker"] == speaker
            and start - float(turns[-1]["end"]) <= MAX_GAP_SECONDS
        ):
            turns[-1]["end"] = max(float(turns[-1]["end"]), end)
            continue

        turns.append(
            {
                "start": start,
                "end": end,
                "speaker": speaker,
            }
        )

    return sorted(turns, key=lambda t: t["start"])


def overlap(a: dict, b: dict) -> float:
    return max(
        0.0,
        min(float(a["end"]), float(b["end"]))
        - max(float(a["start"]), float(b["start"])),
    )


def attach_text(turns: list[dict], segments: list[dict]) -> list[dict]:
    texts_by_turn: list[list[tuple[float, str]]] = [[] for _ in turns]

    for segment in segments:
        text = " ".join(segment["text"].replace("\n", " ").split())

        if not text:
            continue

        best_index = -1
        best_overlap = 0.0

        for index, turn in enumerate(turns):
            current_overlap = overlap(turn, segment)

            if current_overlap > best_overlap:
                best_overlap = current_overlap
                best_index = index

        if best_index >= 0:
            texts_by_turn[best_index].append((float(segment["start"]), text))

    labeled_turns: list[dict] = []

    for turn, texts in zip(turns, texts_by_turn, strict=True):
        texts.sort(key=lambda item: item[0])
        merged_text = " ".join(text for _, text in texts)

        if len(merged_text) >= MIN_TEXT_CHARS:
            labeled_turns.append(
                {
                    "start": round(float(turn["start"]), 3),
                    "end": round(float(turn["end"]), 3),
                    "speaker": turn["speaker"],
                    "text": merged_text,
                }
            )

    return labeled_turns


def build_utterances(turns: list[dict]) -> list[dict]:
    return [
        {
            "utterance_id": index + 1,
            "start": turn["start"],
            "end": turn["end"],
            "speaker": turn["speaker"],
            "text": turn["text"],
        }
        for index, turn in enumerate(turns)
    ]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for diar_path in tqdm(
        sorted(DIARIZATION_DIR.glob("*.json")),
        desc="Building speaker turns",
    ):
        video_id = diar_path.stem
        transcript_path = TRANSCRIPT_DIR / f"{video_id}.json"

        if not transcript_path.exists():
            continue

        diarization = json.loads(diar_path.read_text(encoding="utf-8"))
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))

        turns = merge_segments(diarization["segments"])
        labeled_turns = attach_text(turns, transcript["segments"])
        utterances = build_utterances(labeled_turns)

        result = {
            "video_id": video_id,
            "language_code": transcript["language_code"],
            "language": transcript["language"],
            "is_generated": transcript["is_generated"],
            "utterances": utterances,
        }

        output_path = OUTPUT_DIR / f"{video_id}.json"
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
