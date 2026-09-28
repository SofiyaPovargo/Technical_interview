from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from youtube_transcript_api import YouTubeTranscriptApi

MANIFEST_PATH = Path("data/manifests/videos.csv")
OUTPUT_DIR = Path("data/raw/transcripts")

PREFERRED_LANGUAGES = ["en", "ru"]


def normalize_item(item) -> dict:
    start = float(item.start)
    duration = float(item.duration)

    return {
        "start": round(start, 3),
        "end": round(start + duration, 3),
        "duration": round(duration, 3),
        "text": item.text.replace("\n", " ").strip(),
    }


# end def


def fetch_one(api: YouTubeTranscriptApi, video_id: str) -> dict:
    transcript = api.fetch(video_id, languages=PREFERRED_LANGUAGES)
    segments = [normalize_item(item) for item in transcript]

    return {
        "video_id": video_id,
        "language_code": transcript.language_code,
        "language": transcript.language,
        "is_generated": transcript.is_generated,
        "segments": segments,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MANIFEST_PATH)

    if "status" not in df.columns:
        df["status"] = "pending"

    api = YouTubeTranscriptApi()

    for index, row in tqdm(df.iterrows(), total=len(df), desc="Fetching transcripts"):
        video_id = str(row["video_id"]).strip()
        output_path = OUTPUT_DIR / f"{video_id}.json"

        if output_path.exists():
            df.loc[index, "status"] = "transcript_downloaded"
            continue

        try:
            result = fetch_one(api, video_id)

            output_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            df.loc[index, "status"] = "transcript_downloaded"
            df.loc[index, "transcript_language"] = result["language_code"]
            df.loc[index, "is_generated"] = result["is_generated"]
            df.loc[index, "error"] = ""

        except Exception as error:  # noqa: BLE001
            df.loc[index, "status"] = "transcript_failed"
            df.loc[index, "error"] = f"{type(error).__name__}: {error}"

        df.to_csv(MANIFEST_PATH, index=False)

    df.to_csv(MANIFEST_PATH, index=False)


if __name__ == "__main__":
    main()
# end if
