from pathlib import Path

from build_speaker_turns import attach_text, build_utterances, merge_segments, overlap


def test_merge_segments_merges_same_speaker_with_small_gap() -> None:
    segments = [
        {"start": 0.0, "end": 5.0, "speaker": "A"},
        {"start": 5.5, "end": 8.0, "speaker": "A"},
        {"start": 9.0, "end": 12.0, "speaker": "A"},
        {"start": 8.2, "end": 9.0, "speaker": "B"},
    ]

    turns = merge_segments(segments)

    assert turns[0]["speaker"] == "A"
    assert turns[0]["start"] == 0.0
    assert turns[0]["end"] == 12.0
    assert turns[1]["speaker"] == "B"


def test_merge_segments_splits_large_gap() -> None:
    segments = [
        {"start": 0.0, "end": 5.0, "speaker": "A"},
        {"start": 10.0, "end": 12.0, "speaker": "A"},
    ]

    turns = merge_segments(segments)

    assert len(turns) == 2


def test_overlap() -> None:
    assert overlap({"start": 0.0, "end": 5.0}, {"start": 4.0, "end": 10.0}) == 1.0
    assert overlap({"start": 0.0, "end": 2.0}, {"start": 5.0, "end": 10.0}) == 0.0


def test_attach_text_filters_short_turns(tmp_path: Path) -> None:
    turns = [
        {"start": 0.0, "end": 10.0, "speaker": "A"},
        {"start": 20.0, "end": 21.0, "speaker": "B"},
    ]
    segments = [
        {"start": 0.0, "end": 5.0, "text": "This is a long enough utterance to keep."},
        {"start": 20.0, "end": 20.8, "text": "hi"},
    ]

    labeled = attach_text(turns, segments)

    assert len(labeled) == 1
    assert labeled[0]["speaker"] == "A"


def test_attach_text_assigns_segment_to_most_overlapping_turn() -> None:
    turns = [
        {"start": 0.0, "end": 10.0, "speaker": "A"},
        {"start": 8.0, "end": 20.0, "speaker": "B"},
    ]
    segments = [
        {"start": 0.0, "end": 9.0, "text": "Shared overlap region text."},
    ]

    labeled = attach_text(turns, segments)

    assert len(labeled) == 1
    assert labeled[0]["speaker"] == "A"
    assert "Shared" in labeled[0]["text"]


def test_build_utterances_assigns_ids() -> None:
    turns = [
        {"start": 0.0, "end": 5.0, "speaker": "A", "text": "one"},
        {"start": 6.0, "end": 9.0, "speaker": "B", "text": "two"},
    ]

    utterances = build_utterances(turns)

    assert utterances[0]["utterance_id"] == 1
    assert utterances[1]["utterance_id"] == 2
    assert utterances[1]["speaker"] == "B"
