#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
download_datasets.py

Comprehensive dataset downloader for Phase 1 Japanese VLM training.
Downloads all required datasets from HuggingFace and their corresponding images.

Datasets:
---------
Stage 1-1 (Image Captioning):
  - STAIR Captions (shunk031/STAIR-Captions) + MS-COCO train2014 images
  - LLaVA-CC3M-Pretrain-595K-JA (toshi456/LLaVA-CC3M-Pretrain-595K-JA) + CC-3M images

Stage 1-2 (Instruction Tuning):
  - llm-jp/ja-vg-vqa-conversation + Visual Genome images
  - SakanaAI/JA-VG-VQA-500 + Visual Genome images

Evaluation:
  - SakanaAI/JA-Multi-Image-VQA

Image Sources:
--------------
1. MS-COCO train2014: http://images.cocodataset.org/zips/train2014.zip (~13GB, 82,783 images)
2. CC-3M: Downloaded from URLs in the dataset (variable size, ~595k images)
3. Visual Genome:
   - Part 1: https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip (~10GB, 50k images)
   - Part 2: https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip (~10GB, 58k images)

Usage:
------
# Download all datasets and images
python download_datasets.py --output_dir ./data --download_all

# Download only HuggingFace datasets (no images)
python download_datasets.py --output_dir ./data --datasets_only

# Download only specific datasets
python download_datasets.py --output_dir ./data --datasets stair cc3m_ja

# Download only images for specific sources
python download_datasets.py --output_dir ./data --images coco visual_genome

# Resume interrupted CC-3M image downloads
python download_datasets.py --output_dir ./data --images cc3m --resume

Author: Phase 1 VLM Training Pipeline
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('download_datasets.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

# HuggingFace dataset identifiers
HUGGINGFACE_DATASETS = {
    'stair': 'shunk031/STAIR-Captions',
    'cc3m_ja': 'toshi456/LLaVA-CC3M-Pretrain-595K-JA',
    'ja_vg_vqa': 'llm-jp/ja-vg-vqa-conversation',
    'sakana_vqa': 'SakanaAI/JA-VG-VQA-500',
    'ja_multi_image_vqa': 'SakanaAI/JA-Multi-Image-VQA',
}

# Image download sources
IMAGE_SOURCES = {
    'coco': {
        'name': 'MS-COCO train2014',
        'urls': [
            'http://images.cocodataset.org/zips/train2014.zip',
        ],
        'target_dir': 'coco/train2014',
        'size_gb': 13,
        'num_images': 82783,
        'description': 'MS-COCO training images for STAIR Captions',
    },
    'visual_genome': {
        'name': 'Visual Genome',
        'urls': [
            'https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip',
            'https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip',
        ],
        'target_dir': 'visual_genome',
        'size_gb': 20,
        'num_images': 108077,
        'description': 'Visual Genome images for VQA datasets',
    },
    'cc3m': {
        'name': 'CC-3M (from dataset URLs)',
        'urls': [],  # URLs come from the dataset
        'target_dir': 'cc3m',
        'size_gb': 50,  # Approximate
        'num_images': 595000,
        'description': 'Conceptual Captions 3M images (downloaded from URLs in dataset)',
    },
}

# Request settings
REQUEST_TIMEOUT = 30
REQUEST_RETRIES = 3
DOWNLOAD_CHUNK_SIZE = 8192
MAX_CONCURRENT_DOWNLOADS = 8


# =============================================================================
# Utility Functions
# =============================================================================

def get_file_hash(filepath: Path, algorithm: str = 'md5') -> str:
    """Calculate hash of a file."""
    hash_func = hashlib.new(algorithm)
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hash_func.update(chunk)
    return hash_func.hexdigest()


def download_file(
    url: str,
    output_path: Path,
    chunk_size: int = DOWNLOAD_CHUNK_SIZE,
    timeout: int = REQUEST_TIMEOUT,
    retries: int = REQUEST_RETRIES,
    progress_bar: bool = True,
) -> bool:
    """
    Download a file from URL with retry logic.

    Args:
        url: URL to download from
        output_path: Local path to save file
        chunk_size: Download chunk size
        timeout: Request timeout in seconds
        retries: Number of retry attempts
        progress_bar: Whether to show progress bar

    Returns:
        True if download successful, False otherwise
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(retries):
        try:
            response = requests.get(url, stream=True, timeout=timeout)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            if progress_bar and total_size > 0:
                pbar = tqdm(
                    total=total_size,
                    unit='iB',
                    unit_scale=True,
                    desc=output_path.name[:30],
                )
            else:
                pbar = None

            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        if pbar:
                            pbar.update(len(chunk))

            if pbar:
                pbar.close()

            return True

        except requests.RequestException as e:
            logger.warning(f"Attempt {attempt + 1}/{retries} failed for {url}: {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                logger.error(f"Failed to download {url} after {retries} attempts")
                return False

    return False


def extract_zip(zip_path: Path, extract_to: Path, remove_zip: bool = True) -> bool:
    """
    Extract a zip file.

    Args:
        zip_path: Path to zip file
        extract_to: Directory to extract to
        remove_zip: Whether to remove zip after extraction

    Returns:
        True if extraction successful
    """
    try:
        logger.info(f"Extracting {zip_path.name}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)

        if remove_zip:
            zip_path.unlink()
            logger.info(f"Removed {zip_path.name}")

        return True

    except Exception as e:
        logger.error(f"Failed to extract {zip_path}: {e}")
        return False


# =============================================================================
# HuggingFace Dataset Downloaders
# =============================================================================

def download_huggingface_dataset(
    dataset_name: str,
    output_dir: Path,
    split: Optional[str] = None,
) -> bool:
    """
    Download a dataset from HuggingFace Hub.

    Args:
        dataset_name: HuggingFace dataset identifier
        output_dir: Directory to save dataset
        split: Specific split to download (None for all)

    Returns:
        True if successful
    """
    try:
        from datasets import load_dataset

        logger.info(f"Downloading {dataset_name} from HuggingFace...")

        # Load dataset
        if split:
            dataset = load_dataset(dataset_name, split=split)
        else:
            dataset = load_dataset(dataset_name)

        # Create output directory
        safe_name = dataset_name.replace('/', '_')
        dataset_dir = output_dir / safe_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Save dataset
        if hasattr(dataset, 'save_to_disk'):
            dataset.save_to_disk(str(dataset_dir))
        else:
            # For DatasetDict
            for split_name, split_data in dataset.items():
                split_dir = dataset_dir / split_name
                split_data.save_to_disk(str(split_dir))

        logger.info(f"Saved {dataset_name} to {dataset_dir}")
        return True

    except Exception as e:
        logger.error(f"Failed to download {dataset_name}: {e}")
        return False


def download_all_huggingface_datasets(output_dir: Path, datasets: Optional[List[str]] = None) -> Dict[str, bool]:
    """
    Download all required HuggingFace datasets.

    Args:
        output_dir: Base output directory
        datasets: List of dataset keys to download (None for all)

    Returns:
        Dictionary mapping dataset names to success status
    """
    results = {}
    hf_dir = output_dir / 'huggingface'
    hf_dir.mkdir(parents=True, exist_ok=True)

    datasets_to_download = datasets if datasets else list(HUGGINGFACE_DATASETS.keys())

    for key in datasets_to_download:
        if key not in HUGGINGFACE_DATASETS:
            logger.warning(f"Unknown dataset key: {key}")
            continue

        dataset_name = HUGGINGFACE_DATASETS[key]
        success = download_huggingface_dataset(dataset_name, hf_dir)
        results[key] = success

    return results


# =============================================================================
# Image Downloaders
# =============================================================================

def download_coco_images(output_dir: Path, resume: bool = False) -> bool:
    """
    Download MS-COCO train2014 images for STAIR Captions.

    The STAIR Captions dataset uses images from MS-COCO train2014.
    Total: ~82,783 images (~13GB compressed)

    Args:
        output_dir: Base output directory
        resume: Whether to skip if already exists

    Returns:
        True if successful
    """
    source = IMAGE_SOURCES['coco']
    target_dir = output_dir / 'images' / source['target_dir']

    # Check if already downloaded
    if resume and target_dir.exists():
        existing = len(list(target_dir.glob('*.jpg')))
        if existing >= source['num_images'] * 0.9:  # 90% threshold
            logger.info(f"COCO images already exist ({existing} images). Skipping.")
            return True

    logger.info(f"Downloading {source['name']} (~{source['size_gb']}GB)...")
    logger.info(f"This provides {source['num_images']:,} images for STAIR Captions")

    for url in source['urls']:
        filename = Path(urlparse(url).path).name
        zip_path = output_dir / 'temp' / filename
        zip_path.parent.mkdir(parents=True, exist_ok=True)

        if not download_file(url, zip_path, progress_bar=True):
            return False

        # Extract
        target_dir.mkdir(parents=True, exist_ok=True)
        if not extract_zip(zip_path, target_dir.parent, remove_zip=True):
            return False

    # Verify
    num_images = len(list(target_dir.glob('*.jpg')))
    logger.info(f"Downloaded {num_images:,} COCO images to {target_dir}")

    return True


def download_visual_genome_images(output_dir: Path, resume: bool = False) -> bool:
    """
    Download Visual Genome images for VQA datasets.

    Used by:
    - llm-jp/ja-vg-vqa-conversation
    - SakanaAI/JA-VG-VQA-500

    Total: ~108,077 images (~20GB compressed)

    Args:
        output_dir: Base output directory
        resume: Whether to skip if already exists

    Returns:
        True if successful
    """
    source = IMAGE_SOURCES['visual_genome']
    target_dir = output_dir / 'images' / source['target_dir']

    # Check if already downloaded
    if resume and target_dir.exists():
        existing = len(list(target_dir.rglob('*.jpg')))
        if existing >= source['num_images'] * 0.9:
            logger.info(f"Visual Genome images already exist ({existing} images). Skipping.")
            return True

    logger.info(f"Downloading {source['name']} (~{source['size_gb']}GB)...")
    logger.info(f"This provides {source['num_images']:,} images for VQA datasets")

    target_dir.mkdir(parents=True, exist_ok=True)

    for i, url in enumerate(source['urls'], 1):
        filename = Path(urlparse(url).path).name
        zip_path = output_dir / 'temp' / filename
        zip_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Downloading Visual Genome part {i}/{len(source['urls'])}...")

        if not download_file(url, zip_path, progress_bar=True):
            logger.warning(f"Failed to download {filename}, continuing...")
            continue

        if not extract_zip(zip_path, target_dir, remove_zip=True):
            logger.warning(f"Failed to extract {filename}")

    # Verify
    num_images = len(list(target_dir.rglob('*.jpg')))
    logger.info(f"Downloaded {num_images:,} Visual Genome images to {target_dir}")

    return True


def download_single_cc3m_image(args: Tuple[str, Path, int]) -> Tuple[int, bool]:
    """Download a single CC-3M image."""
    url, output_path, idx = args

    if output_path.exists():
        return idx, True

    try:
        response = requests.get(url, timeout=10, stream=True)
        response.raise_for_status()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        return idx, True

    except Exception:
        return idx, False


def download_cc3m_images(
    output_dir: Path,
    max_images: Optional[int] = None,
    num_workers: int = MAX_CONCURRENT_DOWNLOADS,
    resume: bool = False,
) -> bool:
    """
    Download CC-3M images from URLs in the dataset.

    The LLaVA-CC3M-Pretrain-595K-JA dataset contains URLs for CC-3M images.
    This function downloads images from those URLs.

    Note: This is a time-consuming process. Consider using --max_images
    for initial testing.

    Args:
        output_dir: Base output directory
        max_images: Maximum number of images to download (None for all)
        num_workers: Number of concurrent download workers
        resume: Whether to resume from existing downloads

    Returns:
        True if successful
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library required. Install with: pip install datasets")
        return False

    source = IMAGE_SOURCES['cc3m']
    target_dir = output_dir / 'images' / source['target_dir']
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading CC3M-JA dataset to extract image URLs...")

    try:
        dataset = load_dataset('toshi456/LLaVA-CC3M-Pretrain-595K-JA', split='train')
    except Exception as e:
        logger.error(f"Failed to load CC3M-JA dataset: {e}")
        return False

    # Extract URLs and prepare download tasks
    download_tasks = []
    skipped = 0

    for idx, item in enumerate(dataset):
        if max_images and idx >= max_images:
            break

        # Get image URL or path
        url = item.get('image', item.get('url', ''))
        if not url or not url.startswith('http'):
            continue

        # Create output path based on index
        ext = Path(urlparse(url).path).suffix or '.jpg'
        output_path = target_dir / f"{idx:08d}{ext}"

        if resume and output_path.exists():
            skipped += 1
            continue

        download_tasks.append((url, output_path, idx))

    if skipped > 0:
        logger.info(f"Skipping {skipped} existing images (resume mode)")

    if not download_tasks:
        logger.info("No images to download")
        return True

    logger.info(f"Downloading {len(download_tasks)} CC-3M images with {num_workers} workers...")
    logger.info("This may take several hours for the full dataset.")

    # Download with progress bar
    successful = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(download_single_cc3m_image, task): task for task in download_tasks}

        with tqdm(total=len(download_tasks), desc="CC-3M Images") as pbar:
            for future in as_completed(futures):
                idx, success = future.result()
                if success:
                    successful += 1
                else:
                    failed += 1
                pbar.update(1)

    logger.info(f"CC-3M download complete: {successful} successful, {failed} failed")

    # Save progress info
    progress_file = target_dir / 'download_progress.json'
    with open(progress_file, 'w') as f:
        json.dump({
            'total_attempted': len(download_tasks) + skipped,
            'successful': successful + skipped,
            'failed': failed,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        }, f, indent=2)

    return True


def download_images(
    output_dir: Path,
    sources: Optional[List[str]] = None,
    resume: bool = False,
    max_cc3m_images: Optional[int] = None,
) -> Dict[str, bool]:
    """
    Download images from specified sources.

    Args:
        output_dir: Base output directory
        sources: List of source keys to download (None for all)
        resume: Whether to resume existing downloads
        max_cc3m_images: Maximum CC-3M images to download

    Returns:
        Dictionary mapping source names to success status
    """
    results = {}
    sources_to_download = sources if sources else ['coco', 'visual_genome', 'cc3m']

    for source_key in sources_to_download:
        if source_key == 'coco':
            results['coco'] = download_coco_images(output_dir, resume)
        elif source_key == 'visual_genome':
            results['visual_genome'] = download_visual_genome_images(output_dir, resume)
        elif source_key == 'cc3m':
            results['cc3m'] = download_cc3m_images(
                output_dir,
                max_images=max_cc3m_images,
                resume=resume,
            )
        else:
            logger.warning(f"Unknown image source: {source_key}")

    return results


# =============================================================================
# Verification
# =============================================================================

def verify_downloads(output_dir: Path) -> Dict[str, Dict]:
    """
    Verify all downloaded datasets and images.

    Args:
        output_dir: Base output directory

    Returns:
        Verification report
    """
    report = {
        'huggingface_datasets': {},
        'images': {},
        'status': 'unknown',
    }

    # Check HuggingFace datasets
    hf_dir = output_dir / 'huggingface'
    for key, hf_name in HUGGINGFACE_DATASETS.items():
        safe_name = hf_name.replace('/', '_')
        dataset_path = hf_dir / safe_name

        if dataset_path.exists():
            report['huggingface_datasets'][key] = {
                'exists': True,
                'path': str(dataset_path),
            }
        else:
            report['huggingface_datasets'][key] = {
                'exists': False,
                'path': str(dataset_path),
            }

    # Check images
    images_dir = output_dir / 'images'

    for key, source in IMAGE_SOURCES.items():
        target_dir = images_dir / source['target_dir']

        if target_dir.exists():
            num_images = len(list(target_dir.rglob('*.jpg')))
            expected = source['num_images']
            coverage = num_images / expected * 100 if expected > 0 else 0

            report['images'][key] = {
                'exists': True,
                'path': str(target_dir),
                'num_images': num_images,
                'expected': expected,
                'coverage_percent': round(coverage, 1),
            }
        else:
            report['images'][key] = {
                'exists': False,
                'path': str(target_dir),
            }

    # Overall status
    hf_complete = all(d['exists'] for d in report['huggingface_datasets'].values())
    images_complete = all(
        d.get('exists', False) and d.get('coverage_percent', 0) >= 90
        for d in report['images'].values()
    )

    if hf_complete and images_complete:
        report['status'] = 'complete'
    elif hf_complete or images_complete:
        report['status'] = 'partial'
    else:
        report['status'] = 'incomplete'

    return report


def print_verification_report(report: Dict) -> None:
    """Print a formatted verification report."""
    print("\n" + "=" * 60)
    print("DATASET VERIFICATION REPORT")
    print("=" * 60)

    print("\nHuggingFace Datasets:")
    print("-" * 40)
    for key, info in report['huggingface_datasets'].items():
        status = "OK" if info['exists'] else "MISSING"
        print(f"  {key:20} [{status}]")

    print("\nImage Datasets:")
    print("-" * 40)
    for key, info in report['images'].items():
        if info.get('exists'):
            coverage = info.get('coverage_percent', 0)
            num = info.get('num_images', 0)
            expected = info.get('expected', 0)
            status = f"OK ({num:,}/{expected:,} = {coverage}%)"
        else:
            status = "MISSING"
        print(f"  {key:20} [{status}]")

    print("\n" + "-" * 40)
    print(f"Overall Status: {report['status'].upper()}")
    print("=" * 60 + "\n")


# =============================================================================
# CLI
# =============================================================================

def create_summary_info(output_dir: Path) -> None:
    """Create a summary file with dataset information."""
    summary = {
        'phase': 'Phase 1: Japanese VLM Fine-tuning',
        'datasets': {
            'stage_1_1': {
                'name': 'Image Caption Pretraining',
                'datasets': [
                    {
                        'name': 'STAIR Captions',
                        'huggingface': 'shunk031/STAIR-Captions',
                        'samples': '~330k (CC BY license)',
                        'images': 'MS-COCO train2014',
                        'image_path': 'images/coco/train2014/',
                    },
                    {
                        'name': 'LLaVA-CC3M-Pretrain-595K-JA',
                        'huggingface': 'toshi456/LLaVA-CC3M-Pretrain-595K-JA',
                        'samples': '~595k',
                        'images': 'CC-3M (from URLs)',
                        'image_path': 'images/cc3m/',
                    },
                ],
            },
            'stage_1_2': {
                'name': 'Visual Instruction Tuning',
                'datasets': [
                    {
                        'name': 'ja-vg-vqa-conversation',
                        'huggingface': 'llm-jp/ja-vg-vqa-conversation',
                        'samples': '~90k',
                        'images': 'Visual Genome',
                        'image_path': 'images/visual_genome/',
                    },
                    {
                        'name': 'JA-VG-VQA-500',
                        'huggingface': 'SakanaAI/JA-VG-VQA-500',
                        'samples': '~1.5k',
                        'images': 'Visual Genome',
                        'image_path': 'images/visual_genome/',
                    },
                ],
            },
            'evaluation': {
                'name': 'Evaluation Dataset',
                'datasets': [
                    {
                        'name': 'JA-Multi-Image-VQA',
                        'huggingface': 'SakanaAI/JA-Multi-Image-VQA',
                        'samples': 'Variable',
                        'images': 'Included in dataset',
                    },
                ],
            },
        },
        'image_sources': {
            'coco': {
                'url': 'http://images.cocodataset.org/zips/train2014.zip',
                'size': '~13GB',
                'images': 82783,
                'format': 'JPEG',
            },
            'visual_genome': {
                'urls': [
                    'https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip',
                    'https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip',
                ],
                'size': '~20GB',
                'images': 108077,
                'format': 'JPEG',
            },
            'cc3m': {
                'source': 'URLs from dataset',
                'size': '~50GB (variable)',
                'images': '~595k',
                'format': 'Various (mostly JPEG)',
            },
        },
        'total_storage_required': '~100GB',
    }

    summary_path = output_dir / 'dataset_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Created dataset summary at {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Download datasets for Phase 1 Japanese VLM training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download everything
  python download_datasets.py --output_dir ./data --download_all

  # Download only HuggingFace datasets
  python download_datasets.py --output_dir ./data --datasets_only

  # Download specific datasets
  python download_datasets.py --output_dir ./data --datasets stair cc3m_ja

  # Download only COCO and Visual Genome images
  python download_datasets.py --output_dir ./data --images coco visual_genome

  # Download first 10000 CC-3M images (for testing)
  python download_datasets.py --output_dir ./data --images cc3m --max_cc3m_images 10000

  # Resume interrupted downloads
  python download_datasets.py --output_dir ./data --download_all --resume

  # Verify existing downloads
  python download_datasets.py --output_dir ./data --verify_only
        """
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='./data',
        help='Base output directory for all downloads (default: ./data)'
    )

    parser.add_argument(
        '--download_all',
        action='store_true',
        help='Download all datasets and images'
    )

    parser.add_argument(
        '--datasets_only',
        action='store_true',
        help='Download only HuggingFace datasets (no images)'
    )

    parser.add_argument(
        '--datasets',
        nargs='+',
        choices=list(HUGGINGFACE_DATASETS.keys()),
        help='Specific HuggingFace datasets to download'
    )

    parser.add_argument(
        '--images',
        nargs='+',
        choices=list(IMAGE_SOURCES.keys()),
        help='Specific image sources to download'
    )

    parser.add_argument(
        '--max_cc3m_images',
        type=int,
        default=None,
        help='Maximum number of CC-3M images to download (for testing)'
    )

    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from existing downloads (skip already downloaded files)'
    )

    parser.add_argument(
        '--verify_only',
        action='store_true',
        help='Only verify existing downloads, do not download anything'
    )

    parser.add_argument(
        '--num_workers',
        type=int,
        default=MAX_CONCURRENT_DOWNLOADS,
        help=f'Number of concurrent download workers (default: {MAX_CONCURRENT_DOWNLOADS})'
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Print dataset information
    print("\n" + "=" * 60)
    print("PHASE 1 DATASET DOWNLOADER")
    print("=" * 60)
    print("\nDatasets to be downloaded:")
    print("-" * 40)
    print("\nStage 1-1 (Image Captioning):")
    print("  - STAIR Captions (~330k samples)")
    print("    Images: MS-COCO train2014 (~13GB, 82k images)")
    print("  - LLaVA-CC3M-Pretrain-595K-JA (~595k samples)")
    print("    Images: CC-3M from URLs (~50GB, 595k images)")
    print("\nStage 1-2 (Instruction Tuning):")
    print("  - ja-vg-vqa-conversation (~90k samples)")
    print("  - JA-VG-VQA-500 (~1.5k samples)")
    print("    Images: Visual Genome (~20GB, 108k images)")
    print("\nEvaluation:")
    print("  - JA-Multi-Image-VQA")
    print("-" * 40)
    print(f"\nTotal estimated storage: ~100GB")
    print(f"Output directory: {output_dir.absolute()}")
    print("=" * 60 + "\n")

    # Verify only mode
    if args.verify_only:
        report = verify_downloads(output_dir)
        print_verification_report(report)
        return

    # Create summary
    create_summary_info(output_dir)

    # Determine what to download
    download_datasets_list = None
    download_images_list = None

    if args.download_all:
        download_datasets_list = list(HUGGINGFACE_DATASETS.keys())
        download_images_list = list(IMAGE_SOURCES.keys())
    elif args.datasets_only:
        download_datasets_list = list(HUGGINGFACE_DATASETS.keys())
    else:
        if args.datasets:
            download_datasets_list = args.datasets
        if args.images:
            download_images_list = args.images

    # Download HuggingFace datasets
    if download_datasets_list:
        logger.info("Starting HuggingFace dataset downloads...")
        hf_results = download_all_huggingface_datasets(output_dir, download_datasets_list)

        print("\nHuggingFace download results:")
        for key, success in hf_results.items():
            status = "SUCCESS" if success else "FAILED"
            print(f"  {key}: {status}")

    # Download images
    if download_images_list:
        logger.info("Starting image downloads...")
        image_results = download_images(
            output_dir,
            download_images_list,
            resume=args.resume,
            max_cc3m_images=args.max_cc3m_images,
        )

        print("\nImage download results:")
        for key, success in image_results.items():
            status = "SUCCESS" if success else "FAILED"
            print(f"  {key}: {status}")

    # Final verification
    print("\n" + "=" * 60)
    print("FINAL VERIFICATION")
    print("=" * 60)
    report = verify_downloads(output_dir)
    print_verification_report(report)

    # Save report
    report_path = output_dir / 'verification_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"Verification report saved to {report_path}")
    logger.info("Download complete!")


if __name__ == '__main__':
    main()
