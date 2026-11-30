"""
scripts/upload_raw_outputs.py — upload the git-ignored raw outputs to the
HuggingFace dataset repo, preserving their paths (the inverse of
fetch_raw_outputs.sh). Resumable: re-running skips files already uploaded.

  HF_TOKEN=... python scripts/upload_raw_outputs.py [--repo sethjsa/artefact0]
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
PATTERNS = [
    "results/bench/*/*.jsonl",
    "task-neuron/outputs/*/*.jsonl",
    "task-neuron/cache/*.pt",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="sethjsa/artefact0")
    p.add_argument("--num_workers", type=int, default=8)
    args = p.parse_args()

    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "scripts" / "artefact_card.md"),
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="dataset",
        commit_message="dataset card",
    )
    api.upload_large_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=str(REPO_ROOT),
        allow_patterns=PATTERNS,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
