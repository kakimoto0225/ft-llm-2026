#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
download_datasets.py

Download ConvFinQA, FinQA, TAT-QA datasets from GitHub repositories,
and Domain QA dataset from HuggingFace Hub.

Usage:
    python scripts/download_datasets.py --output_dir /path/to/datasets
    python scripts/download_datasets.py --output_dir /path/to/datasets --datasets DomainQA

Datasets:
    - ConvFinQA: https://github.com/czyssrs/ConvFinQA
    - FinQA: https://github.com/czyssrs/FinQA
    - TAT-QA: https://github.com/NExTplusplus/TAT-QA
    - DomainQA: HuggingFace Yana/ft-llm-2026-domain-specific-qa
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional
from urllib.request import urlretrieve
from urllib.error import URLError

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


# Dataset configurations
DATASETS = {
    "ConvFinQA": {
        "repo_url": "https://github.com/czyssrs/ConvFinQA",
        "zip_url": "https://github.com/czyssrs/ConvFinQA/archive/refs/heads/main.zip",
        "data_dir": "data",
        "expected_files": ["train.json", "train_turn.json", "dev.json", "dev_turn.json"],
        "description": "Conversational Finance Question Answering dataset",
    },
    "FinQA": {
        "repo_url": "https://github.com/czyssrs/FinQA",
        "zip_url": "https://github.com/czyssrs/FinQA/archive/refs/heads/main.zip",
        "data_dir": "dataset",
        "expected_files": ["train.json", "dev.json", "test.json"],
        "description": "Financial Question Answering dataset",
    },
    "TAT-QA": {
        "repo_url": "https://github.com/NExTplusplus/TAT-QA",
        "zip_url": "https://github.com/NExTplusplus/TAT-QA/archive/refs/heads/master.zip",
        "data_dir": "dataset_raw",
        "expected_files": ["tatqa_dataset_train.json", "tatqa_dataset_dev.json"],
        "description": "Tabular And Textual Question Answering dataset",
    },
}

# HuggingFace dataset configurations
HF_DATASETS = {
    "DomainQA": {
        "hf_id": "Yana/ft-llm-2026-domain-specific-qa",
        "description": "Domain-specific financial QA from PDF documents",
    },
}


def download_huggingface_dataset(
    name: str,
    hf_config: dict,
    output_dir: Path,
    force: bool = False,
) -> bool:
    """
    Download a dataset from HuggingFace Hub.

    Args:
        name: Local directory name
        hf_config: HuggingFace dataset configuration dict
        output_dir: Base output directory
        force: Force re-download

    Returns:
        True if download successful
    """
    dataset_dir = output_dir / name
    hf_id = hf_config["hf_id"]

    if dataset_dir.exists() and not force:
        logger.info(f"[{name}] Already exists at {dataset_dir}")
        return True

    logger.info(f"[{name}] Downloading from HuggingFace: {hf_id}")

    try:
        from datasets import load_dataset

        dataset = load_dataset(hf_id)

        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Save each split; fall back to parquet for datasets with binary columns (e.g. images)
        for split_name, split_data in dataset.items():
            split_path = dataset_dir / f"{split_name}.json"
            try:
                split_data.to_json(str(split_path), force_ascii=False)
                logger.info(f"  Saved {split_name}: {len(split_data)} samples -> {split_path.name}")
            except (UnicodeDecodeError, UnicodeEncodeError, TypeError):
                # Dataset contains binary data (images, etc.) – save as parquet instead
                split_path = dataset_dir / f"{split_name}.parquet"
                split_data.to_parquet(str(split_path))
                logger.info(f"  Saved {split_name}: {len(split_data)} samples -> {split_path.name} (parquet, binary data)")

        logger.info(f"[{name}] Successfully downloaded to {dataset_dir}")
        return True

    except ImportError:
        logger.error(f"[{name}] 'datasets' library required. Install with: pip install datasets")
        return False
    except Exception as e:
        logger.error(f"[{name}] Download failed: {e}")
        return False


def download_with_progress(url: str, dest_path: Path) -> bool:
    """Download a file with progress indication."""
    try:
        logger.info(f"Downloading from {url}")

        def progress_hook(count, block_size, total_size):
            if total_size > 0:
                percent = min(100, count * block_size * 100 // total_size)
                print(f"\r  Progress: {percent}%", end="", flush=True)

        urlretrieve(url, dest_path, reporthook=progress_hook)
        print()  # New line after progress
        return True
    except URLError as e:
        logger.error(f"Failed to download: {e}")
        return False


def download_with_git(repo_url: str, dest_dir: Path) -> bool:
    """Download repository using git clone (sparse checkout for efficiency)."""
    try:
        logger.info(f"Cloning repository: {repo_url}")

        # Use git clone with depth=1 for faster download
        result = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(dest_dir)],
            capture_output=True,
            text=True,
            timeout=300
        )

        if result.returncode == 0:
            logger.info("Git clone successful")
            return True
        else:
            logger.warning(f"Git clone failed: {result.stderr}")
            return False

    except subprocess.TimeoutExpired:
        logger.warning("Git clone timed out")
        return False
    except FileNotFoundError:
        logger.warning("Git not found, falling back to zip download")
        return False


def download_dataset(
    name: str,
    config: dict,
    output_dir: Path,
    force: bool = False,
    use_git: bool = True,
) -> bool:
    """
    Download a single dataset.

    Args:
        name: Dataset name (e.g., "ConvFinQA")
        config: Dataset configuration dict
        output_dir: Base output directory
        force: Force re-download even if exists
        use_git: Try git clone first (faster for large repos)

    Returns:
        True if download successful
    """
    dataset_dir = output_dir / name

    # Check if already exists
    if dataset_dir.exists() and not force:
        # Verify expected files
        missing_files = []
        for expected in config["expected_files"]:
            check_path = dataset_dir / expected
            if not check_path.exists():
                check_path = dataset_dir / config["data_dir"] / expected
            if not check_path.exists():
                missing_files.append(expected)

        if not missing_files:
            logger.info(f"[{name}] Already exists at {dataset_dir}")
            return True
        else:
            logger.warning(f"[{name}] Missing files: {missing_files}, re-downloading...")

    logger.info(f"[{name}] Downloading {config['description']}")

    # Create temp directory for download
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # Try git clone first if available
        git_success = False
        if use_git:
            clone_dir = temp_path / "repo"
            git_success = download_with_git(config["repo_url"], clone_dir)

        if not git_success:
            # Fallback to zip download
            zip_path = temp_path / f"{name}.zip"
            if not download_with_progress(config["zip_url"], zip_path):
                logger.error(f"[{name}] Download failed")
                return False

            # Extract zip
            logger.info(f"[{name}] Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(temp_path)

            # Find extracted directory (usually has -main or -master suffix)
            extracted_dirs = [d for d in temp_path.iterdir() if d.is_dir() and d.name != "repo"]
            if not extracted_dirs:
                logger.error(f"[{name}] No directory found after extraction")
                return False

            clone_dir = extracted_dirs[0]

        # Copy data files to output directory
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Find and copy data directory
        data_src = clone_dir / config["data_dir"]
        if data_src.exists() and data_src.is_dir():
            logger.info(f"[{name}] Copying data from {config['data_dir']}/")
            for item in data_src.iterdir():
                if item.is_file() and item.suffix == '.json':
                    shutil.copy2(item, dataset_dir / item.name)
                    logger.info(f"  Copied: {item.name}")
        else:
            # Some repos (e.g. ConvFinQA) store data as a zip archive inside the repo
            # Try extracting data.zip or {data_dir}.zip first
            extracted_from_zip = False
            for zip_name in [f"{config['data_dir']}.zip", "data.zip", "dataset.zip"]:
                inner_zip = clone_dir / zip_name
                if inner_zip.exists():
                    logger.info(f"[{name}] Found inner archive: {zip_name}, extracting...")
                    with zipfile.ZipFile(inner_zip, 'r') as zf:
                        zf.extractall(clone_dir)
                    # Re-check for data directory after extraction
                    if data_src.exists() and data_src.is_dir():
                        for item in data_src.iterdir():
                            if item.is_file() and item.suffix == '.json':
                                shutil.copy2(item, dataset_dir / item.name)
                                logger.info(f"  Copied: {item.name}")
                        extracted_from_zip = True
                    else:
                        # ZIP may have extracted files at clone_dir level
                        for item in clone_dir.rglob("*.json"):
                            if any(part.startswith('.') for part in item.parts):
                                continue
                            if any(exp in item.name for exp in ['train', 'dev', 'test', 'tatqa']):
                                shutil.copy2(item, dataset_dir / item.name)
                                logger.info(f"  Copied: {item.name}")
                                extracted_from_zip = True
                    break

            if not extracted_from_zip:
                # Fallback: copy JSON files from root
                logger.info(f"[{name}] Looking for JSON files in repository root")
                for item in clone_dir.rglob("*.json"):
                    if any(part.startswith('.') for part in item.parts):
                        continue
                    if any(exp in item.name for exp in ['train', 'dev', 'test', 'tatqa']):
                        rel_path = item.relative_to(clone_dir)
                        dest = dataset_dir / item.name
                        shutil.copy2(item, dest)
                        logger.info(f"  Copied: {rel_path} -> {item.name}")

    # Verify download
    missing_files = []
    for expected in config["expected_files"]:
        if not (dataset_dir / expected).exists():
            missing_files.append(expected)

    if missing_files:
        logger.warning(f"[{name}] Warning: Some expected files not found: {missing_files}")
        # List what was actually downloaded
        logger.info(f"[{name}] Files in {dataset_dir}:")
        for f in dataset_dir.iterdir():
            logger.info(f"  - {f.name}")
    else:
        logger.info(f"[{name}] Successfully downloaded to {dataset_dir}")

    return True


def create_download_summary(output_dir: Path, results: dict) -> None:
    """Create a summary file of downloaded datasets."""
    summary_path = output_dir / "download_summary.json"

    summary = {
        "download_completed": True,
        "datasets": {}
    }

    for name, success in results.items():
        dataset_dir = output_dir / name

        files = []
        if dataset_dir.exists():
            files = [f.name for f in dataset_dir.iterdir() if f.is_file()]

        entry = {
            "success": success,
            "path": str(dataset_dir),
            "files": files,
        }

        if name in DATASETS:
            config = DATASETS[name]
            entry["expected_files"] = config["expected_files"]
            entry["repo_url"] = config["repo_url"]
        elif name in HF_DATASETS:
            hf_config = HF_DATASETS[name]
            entry["hf_id"] = hf_config["hf_id"]

        summary["datasets"][name] = entry

    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Download summary saved to {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Download ConvFinQA, FinQA, TAT-QA, and DomainQA datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download to default path
    python scripts/download_datasets.py --output_dir ./datasets

    # Download specific dataset only
    python scripts/download_datasets.py --output_dir ./datasets --datasets ConvFinQA

    # Download DomainQA from HuggingFace
    python scripts/download_datasets.py --output_dir ./datasets --datasets DomainQA

    # Force re-download
    python scripts/download_datasets.py --output_dir ./datasets --force
        """
    )

    parser.add_argument(
        '--output_dir', '-o',
        type=str,
        default='./datasets',
        help='Output directory for datasets (default: ./datasets)'
    )

    parser.add_argument(
        '--datasets', '-d',
        type=str,
        nargs='+',
        choices=list(DATASETS.keys()) + list(HF_DATASETS.keys()) + ['all'],
        default=['all'],
        help='Datasets to download (default: all)'
    )

    parser.add_argument(
        '--force', '-f',
        action='store_true',
        help='Force re-download even if datasets exist'
    )

    parser.add_argument(
        '--no-git',
        action='store_true',
        help='Do not use git clone (use zip download only)'
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which datasets to download
    if 'all' in args.datasets:
        github_to_download = list(DATASETS.keys())
        hf_to_download = list(HF_DATASETS.keys())
    else:
        github_to_download = [d for d in args.datasets if d in DATASETS]
        hf_to_download = [d for d in args.datasets if d in HF_DATASETS]

    all_to_download = github_to_download + hf_to_download

    logger.info("=" * 60)
    logger.info("Financial QA Dataset Downloader")
    logger.info("=" * 60)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Datasets: {', '.join(all_to_download)}")
    logger.info("=" * 60)

    # Download GitHub datasets
    results = {}
    for name in github_to_download:
        config = DATASETS[name]
        success = download_dataset(
            name=name,
            config=config,
            output_dir=output_dir,
            force=args.force,
            use_git=not args.no_git,
        )
        results[name] = success

    # Download HuggingFace datasets
    for name in hf_to_download:
        hf_config = HF_DATASETS[name]
        success = download_huggingface_dataset(
            name=name,
            hf_config=hf_config,
            output_dir=output_dir,
            force=args.force,
        )
        results[name] = success

    # Create summary
    create_download_summary(output_dir, results)

    # Print final status
    logger.info("")
    logger.info("=" * 60)
    logger.info("Download Summary")
    logger.info("=" * 60)

    all_success = True
    for name, success in results.items():
        status = "OK" if success else "FAILED"
        logger.info(f"  {name}: {status}")
        if not success:
            all_success = False

    logger.info("=" * 60)

    if all_success:
        logger.info("All datasets downloaded successfully!")
        logger.info("")
        logger.info("Dataset paths:")
        for name in all_to_download:
            logger.info(f"  {name}: {output_dir / name}")
    else:
        logger.error("Some datasets failed to download")
        sys.exit(1)


if __name__ == "__main__":
    main()
