from pathlib import Path

import pytest

from build_role_dataset import build_dataset, collect_utterances, group_by_roles


@pytest.fixture
def sample_utterances() -> list[dict]:
    return [
        {
            "video_id": "video_a",
            "utterance_id": 1,
            "start": 0.0,
            "end": 5.0,
            "text": "What is linear regression?",
            "role": "interviewer",
            "role_confidence": 0.9,
            "role_reason": "asks a question",
        },
        {
            "video_id": "video_a",
            "utterance_id": 2,
            "start": 5.0,
            "end": 10.0,
            "text": "It is a linear model.",
            "role": "candidate",
            "role_confidence": 0.95,
            "role_reason": "answers the question",
        },
        {
            "video_id": "video_b",
            "utterance_id": 1,
            "start": 1.0,
            "end": 2.0,
            "text": "Subscribe!",
            "role": "other",
            "role_confidence": 0.8,
            "role_reason": "narrator",
        },
    ]


def test_group_by_roles_partitions_utterances(sample_utterances: list[dict]) -> None:
    grouped = group_by_roles(sample_utterances)

    assert grouped["interviewer"] == [sample_utterances[0]]
    assert grouped["candidate"] == [sample_utterances[1]]
    assert grouped["other"] == [sample_utterances[2]]


def test_build_dataset_adds_video_id_and_stats(sample_utterances: list[dict]) -> None:
    dataset = build_dataset(sample_utterances, ["video_a", "video_b"])

    assert dataset["roles"]["interviewer"][0]["video_id"] == "video_a"
    assert dataset["stats"]["total"] == 3
    assert dataset["stats"]["interviewer"] == 1
    assert dataset["stats"]["candidate"] == 1
    assert dataset["stats"]["other"] == 1
    assert dataset["stats"]["videos"] == ["video_a", "video_b"]
    assert dataset["stats"]["missing_videos"] == []


def test_build_dataset_reports_missing_videos(sample_utterances: list[dict]) -> None:
    dataset = build_dataset(sample_utterances, ["video_a", "video_b", "video_c"])

    assert dataset["stats"]["missing_videos"] == ["video_c"]


def test_collect_utterances_flattens_role_files(tmp_path: Path) -> None:
    role_dir = tmp_path

    (role_dir / "a.json").write_text(
        '{"video_id": "video_a", "utterances": [{"utterance_id": 1, '
        '"start": 0.0, "end": 5.0, "text": "q", "role": "interviewer", '
        '"role_confidence": 0.9, "role_reason": "r"}]}',
        encoding="utf-8",
    )

    utterances = collect_utterances(role_dir)

    assert utterances[0]["video_id"] == "video_a"
    assert utterances[0]["role"] == "interviewer"


def test_unknown_role_is_dropped_from_grouping(sample_utterances: list[dict]) -> None:
    sample_utterances.append(
        {
            "video_id": "video_c",
            "utterance_id": 1,
            "start": 0.0,
            "end": 1.0,
            "text": "???",
            "role": "unknown_role",
            "role_confidence": 0.5,
            "role_reason": "unclear",
        }
    )

    grouped = group_by_roles(sample_utterances)
    all_roles = [item for items in grouped.values() for item in items]

    assert len(all_roles) == len(sample_utterances) - 1
