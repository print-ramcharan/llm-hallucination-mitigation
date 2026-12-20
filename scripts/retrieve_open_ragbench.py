"""Retrieve and store test files from HuggingFace dataset vectara/open_ragbench.

Downloads test files from https://huggingface.co/datasets/vectara/open_ragbench:
- pdf/arxiv/queries.json
- pdf/arxiv/qrels.json
- pdf/arxiv/answers.json
- pdf/arxiv/corpus/*.json (benchmark arXiv technical papers)

Ensures all files are placed in an isolated directory excluded by .gitignore.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Repository root setup
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BENCHMARK_DOCS = [
    "2410.14077v2",  # cs.SY (Systems and Control)
    "2401.07294v4",  # stat.ME (Statistics & Multilevel Metamodels)
    "2410.11774v2",  # cs.CV (Computer Vision)
    "2406.17972v3",  # cs.LG / cs.CL (Machine Learning & Language Modeling)
    "2412.10128v2",  # cs.LG / stat.AP (Latent Factor Models)
]

ADDITIONAL_TEST_DOCS = [
    "2403.13015v2",
    "2403.20331v2",
    "2404.09796v2",
    "2405.04904v2",
    "2405.11284v3",
    "2405.17070v2",
    "2406.14174v3",
    "2406.18052v3",
    "2407.17674v2",
    "2408.02322v2",
    "2408.04307v3",
    "2409.02275v2",
    "2411.13384v2",
    "2412.10243v3",
    "2412.15239v2",
]


def retrieve_open_ragbench(
    target_dir: Path,
    repo_id: str = "vectara/open_ragbench",
    include_extended: bool = True,
) -> dict[str, Path]:
    """Retrieve test files from HuggingFace dataset into target directory."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError(
            "huggingface_hub package is required. Install via `pip install huggingface_hub`."
        )

    # Disable HF symlinks warning on Windows
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    arxiv_dir = target_dir / "pdf" / "arxiv"
    corpus_dir = arxiv_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    downloaded: dict[str, Path] = {}

    # Core evaluation files
    core_files = [
        "pdf/arxiv/queries.json",
        "pdf/arxiv/qrels.json",
        "pdf/arxiv/answers.json",
    ]

    print(f"Retrieving core benchmark test files from https://huggingface.co/datasets/{repo_id}...")
    for rel_path in core_files:
        dest_path = target_dir / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if not dest_path.exists():
            print(f"Downloading {rel_path}...")
            cached = hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset")
            shutil.copy2(cached, dest_path)
            print(f" -> Saved to {dest_path}")
        else:
            print(f" -> Already exists: {dest_path}")
        downloaded[rel_path] = dest_path

    # Technical corpus documents
    docs_to_fetch = list(BENCHMARK_DOCS)
    if include_extended:
        docs_to_fetch.extend(ADDITIONAL_TEST_DOCS)

    print(f"Retrieving {len(docs_to_fetch)} technical paper corpus files...")
    for doc_id in docs_to_fetch:
        rel_path = f"pdf/arxiv/corpus/{doc_id}.json"
        dest_path = target_dir / rel_path
        if not dest_path.exists():
            print(f"Downloading {rel_path}...")
            cached = hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset")
            shutil.copy2(cached, dest_path)
            print(f" -> Saved to {dest_path}")
        else:
            print(f" -> Already exists: {dest_path}")
        downloaded[rel_path] = dest_path

    print(f"Successfully retrieved {len(downloaded)} test files into separate directory: {target_dir}")
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=REPO_ROOT / "data" / "open_ragbench",
        help="Target folder to keep retrieved test files (default: data/open_ragbench)",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="vectara/open_ragbench",
        help="HuggingFace dataset repository ID",
    )
    args = parser.parse_args()

    retrieve_open_ragbench(target_dir=args.target_dir, repo_id=args.repo_id)


if __name__ == "__main__":
    main()
