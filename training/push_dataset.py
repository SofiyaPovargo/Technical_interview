"""Upload the local dataset folder to Hugging Face Hub as a (private) dataset.

    export HF_TOKEN=hf_...
    python push_dataset.py --data-dir "/path/to/ыща/data" --repo-id <login>/ds-interviewer-sft

Then in Colab:
    datasets.load_dataset("<login>/ds-interviewer-sft", split="train")
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set")

    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=not args.public,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(args.data_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="upload interviewer SFT dataset",
    )
    print(f"dataset uploaded: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
