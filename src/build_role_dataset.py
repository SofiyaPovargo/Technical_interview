from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

MANIFEST_PATH = Path("data/manifests/videos.csv")
ROLE_DIR = Path("data/interim/role_predictions")
OUTPUT_PATH = Path("data/interim/dataset_by_roles.json")

ROLES = ["interviewer", "candidate", "other"]


def collect_utterances(role_dir: Path) -> list[dict]:
    utterances: list[dict] = []

    for role_path in tqdm(
        sorted(role_dir.glob("*.json")),
        desc="Collecting role predictions",
    ):
        source = json.loads(role_path.read_text(encoding="utf-8"))
        video_id = source["video_id"]

        for utterance in source["utterances"]:
            utterances.append(
                {
                    "video_id": video_id,
                    "utterance_id": int(utterance["utterance_id"]),
                    "start": float(utterance["start"]),
                    "end": float(utterance["end"]),
                    "text": utterance["text"],
                    "role": utterance["role"],
                    "role_confidence": float(utterance["role_confidence"]),
                    "role_reason": utterance["role_reason"],
                }
            )

    return utterances


def expected_video_ids(manifest_path: Path) -> list[str]:
    df = pd.read_csv(manifest_path)
    return [str(video_id).strip() for video_id in df["video_id"]]


def group_by_roles(utterances: list[dict]) -> dict[str, list[dict]]:
    return {
        role: [item for item in utterances if item["role"] == role] for role in ROLES
    }


def build_dataset(utterances: list[dict], expected_ids: list[str]) -> dict:
    grouped = group_by_roles(utterances)
    actual_ids = sorted({item["video_id"] for item in utterances})
    missing_ids = sorted(set(expected_ids) - set(actual_ids))

    return {
        "roles": grouped,
        "stats": {
            "total": len(utterances),
            **{role: len(grouped[role]) for role in ROLES},
            "videos": actual_ids,
            "missing_videos": missing_ids,
        },
    }


def main() -> None:
    expected_ids = expected_video_ids(MANIFEST_PATH)
    utterances = collect_utterances(ROLE_DIR)
    dataset = build_dataset(utterances, expected_ids)

    OUTPUT_PATH.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stats = dataset["stats"]
    print(
        f"Saved {stats['total']} utterances "
        f"(interviewer={stats['interviewer']}, "
        f"candidate={stats['candidate']}, "
        f"other={stats['other']}) to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
