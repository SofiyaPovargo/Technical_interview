"""Validate and normalize the interviewer SFT dataset.

Input is the dataset produced by the `ыща` pipeline:
    data/train.jsonl, data/val.jsonl  -> {"messages": [...], "meta": {...}}

Output keeps only valid chat examples:
    prepared/train.jsonl, prepared/val.jsonl, prepared/report.json

Only the standard library is required. If `transformers` is installed, the
script also reports real token-length percentiles for the chosen model.

Usage:
    python prepare_data.py --data-dir /path/to/ыща/data --out-dir prepared
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

VALID_ROLES = {"system", "user", "assistant"}


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def validate_example(example: dict) -> tuple[bool, str]:
    messages = example.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return False, "too few messages"
    if messages[0].get("role") != "system":
        return False, "first message is not system"
    roles = [m.get("role") for m in messages]
    if any(role not in VALID_ROLES for role in roles):
        return False, "unknown role"
    body = roles[1:]
    for offset, role in enumerate(body):
        expected = "user" if offset % 2 == 0 else "assistant"
        if role != expected:
            return False, "roles do not alternate user/assistant"
    if roles[-1] != "assistant":
        return False, "last message is not assistant"
    if any(not (m.get("content") or "").strip() for m in messages):
        return False, "empty content"
    return True, ""


def filter_examples(rows: list[dict], variant: str) -> tuple[list[dict], Counter]:
    kept: list[dict] = []
    stats: Counter = Counter()
    for example in rows:
        ok, reason = validate_example(example)
        if not ok:
            stats[f"drop:{reason}"] += 1
            continue
        meta = example.get("meta") or {}
        if variant != "all" and meta.get("system_variant") != variant:
            stats[f"drop:variant_{meta.get('system_variant')}"] += 1
            continue
        kept.append({"messages": example["messages"], "meta": meta})
        stats["kept"] += 1
    return kept, stats


def token_stats(rows: list[dict], tokenizer_name: str) -> dict | None:
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    except Exception as exc:
        print(f"[warn] tokenizer {tokenizer_name} unavailable: {exc}")
        return None

    lengths: list[int] = []
    for example in rows:
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        lengths.append(len(tokenizer(text).input_ids))
    lengths.sort()
    n = len(lengths)
    if n == 0:
        return None
    return {
        "min": lengths[0],
        "p50": lengths[n // 2],
        "p90": lengths[int(n * 0.9)],
        "p99": lengths[int(n * 0.99)],
        "max": lengths[-1],
        "over_2048": sum(1 for value in lengths if value > 2048),
        "over_4096": sum(1 for value in lengths if value > 4096),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with train.jsonl/val.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    parser.add_argument("--variant", choices=["all", "A", "B"], default="all")
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--no-tokenizer", action="store_true")
    args = parser.parse_args()

    report: dict = {"variant": args.variant}
    for split in ("train", "val"):
        source = args.data_dir / f"{split}.jsonl"
        if not source.exists():
            raise SystemExit(f"missing {source}")
        rows = read_jsonl(source)
        kept, stats = filter_examples(rows, args.variant)
        write_jsonl(args.out_dir / f"{split}.jsonl", kept)
        report[split] = {"rows": len(rows), "kept": len(kept), "stats": dict(stats)}
        print(f"{split}: kept {len(kept)} / {len(rows)}")
        if not args.no_tokenizer:
            stats_tokens = token_stats(kept, args.tokenizer)
            if stats_tokens:
                report[split]["tokens"] = stats_tokens
                print(f"  tokens: {stats_tokens}")

    (args.out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"report saved to {args.out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
