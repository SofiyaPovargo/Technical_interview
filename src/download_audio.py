from __future__ import annotations

from pathlib import Path

import pandas as pd
import yt_dlp
from tqdm import tqdm

MANIFEST_PATH = Path("data/manifests/videos.csv")
AUDIO_DIR = Path("data/raw/audio")


def download_audio(video_id: str, url: str, output_path: Path) -> None:
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(output_path.with_suffix("")),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "128",
            },
            {
                "key": "FFmpegPostProcessor",
                "preferredcodec": "wav",
            },
        ],
        "postprocessor_args": ["-ar", "16000", "-ac", "1"],
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MANIFEST_PATH)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading audio"):
        video_id = str(row["video_id"]).strip()
        url = str(row["url"]).strip()
        output_path = AUDIO_DIR / f"{video_id}.wav"

        if output_path.exists() and output_path.stat().st_size > 0:
            continue

        download_audio(video_id, url, output_path)


if __name__ == "__main__":
    main()
