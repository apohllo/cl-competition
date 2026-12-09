"""Publish competition dataset splits to HuggingFace Hub.

Uploads:
- `public/train` + `public/val` -> public (or gated) student HF Dataset repo.
- `private/test_id` + `private/test_ood` -> PRIVATE instructor-only HF Dataset repo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def upload_folder_as_dataset(
    api: HfApi,
    folder: Path,
    repo_id: str,
    private: bool,
) -> None:
    if not folder.exists():
        raise FileNotFoundError(f"Directory does not exist: {folder}")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Polish SLM competition dataset splits",
    )
    print(f"[publish_hf] Uploaded {folder} -> https://huggingface.co/datasets/{repo_id} (private={private})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish competition dataset splits to HuggingFace Hub.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--public-repo", type=str, required=True, help="HF Dataset repo ID for train+val")
    parser.add_argument(
        "--public-private-flag",
        action="store_true",
        help="Make the student repo private/gated instead of public.",
    )
    parser.add_argument(
        "--private-test-repo",
        type=str,
        default=None,
        help="Optional PRIVATE HF Dataset repo ID for instructor-only test_id+test_ood.",
    )
    args = parser.parse_args()

    api = HfApi()
    upload_folder_as_dataset(
        api=api,
        folder=args.processed_dir / "public",
        repo_id=args.public_repo,
        private=args.public_private_flag,
    )
    if args.private_test_repo:
        upload_folder_as_dataset(
            api=api,
            folder=args.processed_dir / "private",
            repo_id=args.private_test_repo,
            private=True,  # Always enforce private=True for test splits
        )


if __name__ == "__main__":
    main()
