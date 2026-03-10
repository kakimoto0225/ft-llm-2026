#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
download_datasets.py

Unified dataset downloader for all evaluation benchmarks.
Downloads and prepares datasets that are not bundled in the repository.

Datasets handled:
  - EDINET-Bench (SakanaAI/EDINET-Bench) -> eval/EDINET_Bench/dataset/
  - JDocQA annotations (shunk031/JDocQA)  -> eval/JDocQA/dataset/annotation_files/
  - JDocQA PDF files                      -> eval/JDocQA/dataset/pdf_files/
  - GSM8K (openai/gsm8k)                 -> auto-cached by HF datasets
  - MGSM-ja (juletxara/mgsm)             -> auto-cached by HF datasets

Usage:
    python eval/download_datasets.py                     # Download all
    python eval/download_datasets.py --dataset edinet    # EDINET only
    python eval/download_datasets.py --dataset jdocqa    # JDocQA only
    python eval/download_datasets.py --dataset gsm8k     # GSM8K only
    python eval/download_datasets.py --dataset mgsm      # MGSM-ja only
"""

import argparse
import json
import logging
import os
import sys
import zipfile
from pathlib import Path
from typing import List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

EVAL_ROOT = Path(__file__).parent


def download_edinet(cache_dir: Optional[str] = None, force: bool = False) -> None:
    """Download EDINET-Bench datasets from HuggingFace and save as local JSON."""
    from datasets import load_dataset

    output_dir = EVAL_ROOT / "EDINET_Bench" / "dataset"
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = {
        "fraud_detection": {"label_col": "label", "splits": ["train", "test"]},
        "earnings_forecast": {"label_col": "label", "splits": ["train", "test"]},
        "industry_prediction": {"label_col": "industry", "splits": ["train"]},
    }

    for task_name, info in configs.items():
        out_path = output_dir / f"{task_name}.json"
        if out_path.exists() and not force:
            logger.info(f"[EDINET] {task_name}.json already exists, skipping (use --force to re-download)")
            continue

        logger.info(f"[EDINET] Downloading {task_name} from SakanaAI/EDINET-Bench ...")
        ds = load_dataset("SakanaAI/EDINET-Bench", task_name, cache_dir=cache_dir)

        result = {}
        for split in info["splits"]:
            if split not in ds:
                logger.warning(f"[EDINET] Split '{split}' not found for {task_name}")
                continue

            records = []
            for row in ds[split]:
                record = {}
                # Core text fields
                for key in ["text", "summary", "meta", "bs", "pl", "cf", "edinet_code", "doc_id"]:
                    if key in row:
                        record[key] = row[key]

                # Label
                label_col = info["label_col"]
                if label_col in row:
                    record["label" if label_col == "label" else "industry"] = row[label_col]

                # Extra fields for specific tasks
                if task_name == "fraud_detection":
                    for key in ["explanation", "ammended_doc_id"]:
                        if key in row:
                            record[key] = row[key]
                elif task_name == "earnings_forecast":
                    for key in ["naive_prediction"]:
                        if key in row:
                            record[key] = row[key]

                records.append(record)

            result[split] = records
            logger.info(f"[EDINET] {task_name}/{split}: {len(records)} samples")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        logger.info(f"[EDINET] Saved {out_path}")

    logger.info("[EDINET] Download complete!")


def download_jdocqa_annotations(cache_dir: Optional[str] = None, force: bool = False) -> None:
    """Download JDocQA annotation files from GitHub."""
    import urllib.request

    ann_dir = EVAL_ROOT / "JDocQA" / "dataset" / "annotation_files"
    ann_dir.mkdir(parents=True, exist_ok=True)

    base_url = "https://raw.githubusercontent.com/mizuumi/JDocQA/main/dataset/annotation_files"
    files = {
        "jdocqa_train_all.json": f"{base_url}/jdocqa_train_all.json",
        "jdocqa_validation_all.json": f"{base_url}/jdocqa_validation_all.json",
        "jdocqa_test_all.json": f"{base_url}/jdocqa_test_all.json",
    }

    for filename, url in files.items():
        out_path = ann_dir / filename
        if out_path.exists() and not force:
            logger.info(f"[JDocQA] {filename} already exists, skipping")
            continue

        logger.info(f"[JDocQA] Downloading {filename} ...")
        try:
            urllib.request.urlretrieve(url, str(out_path))
            # Verify JSONL
            with open(out_path, "r", encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())
            logger.info(f"[JDocQA] Saved {out_path} ({count} records)")
        except Exception as e:
            logger.error(f"[JDocQA] Failed to download {filename}: {e}")
            if out_path.exists():
                out_path.unlink()


def download_jdocqa_pdfs(cache_dir: Optional[str] = None, force: bool = False) -> None:
    """Download JDocQA PDF files."""
    import urllib.request

    pdf_dir = EVAL_ROOT / "JDocQA" / "dataset" / "pdf_files"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # Check if PDFs already exist
    existing_pdfs = list(pdf_dir.glob("*.pdf"))
    if len(existing_pdfs) > 100 and not force:
        logger.info(f"[JDocQA] {len(existing_pdfs)} PDFs already exist, skipping (use --force to re-download)")
        return

    zip_url = "https://vlm-lab-fileshare.s3.ap-northeast-1.amazonaws.com/pdf_files.zip"
    zip_path = pdf_dir.parent / "pdf_files.zip"

    logger.info("[JDocQA] Downloading PDF files (this may take a while) ...")
    try:
        urllib.request.urlretrieve(zip_url, str(zip_path))
        logger.info(f"[JDocQA] Downloaded {zip_path}")

        # Extract
        logger.info("[JDocQA] Extracting PDFs ...")
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            for member in zf.namelist():
                basename = os.path.basename(member)
                if basename.lower().endswith(".pdf"):
                    target = pdf_dir / basename
                    with zf.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())

        extracted = list(pdf_dir.glob("*.pdf"))
        logger.info(f"[JDocQA] Extracted {len(extracted)} PDF files")

        # Clean up zip
        zip_path.unlink()
    except Exception as e:
        logger.error(f"[JDocQA] Failed to download/extract PDFs: {e}")
        if zip_path.exists():
            zip_path.unlink()


def download_gsm8k(cache_dir: Optional[str] = None) -> None:
    """Pre-download GSM8K dataset via HuggingFace datasets."""
    from datasets import load_dataset

    logger.info("[GSM8K] Downloading openai/gsm8k ...")
    ds = load_dataset("openai/gsm8k", "main", cache_dir=cache_dir)
    logger.info(f"[GSM8K] train: {len(ds['train'])}, test: {len(ds['test'])} samples")
    logger.info("[GSM8K] Dataset cached successfully!")


def download_mgsm(cache_dir: Optional[str] = None) -> None:
    """Pre-download MGSM Japanese dataset via HuggingFace datasets."""
    from datasets import load_dataset

    logger.info("[MGSM] Downloading juletxara/mgsm (ja) ...")
    ds = load_dataset("juletxara/mgsm", "ja", cache_dir=cache_dir)
    logger.info(f"[MGSM] train: {len(ds['train'])}, test: {len(ds['test'])} samples")
    logger.info("[MGSM] Dataset cached successfully!")


def verify_datasets() -> dict:
    """Check which datasets are available locally."""
    status = {}

    # EDINET
    edinet_dir = EVAL_ROOT / "EDINET_Bench" / "dataset"
    edinet_tasks = ["fraud_detection", "earnings_forecast", "industry_prediction"]
    edinet_ok = all((edinet_dir / f"{t}.json").exists() for t in edinet_tasks)
    status["edinet"] = edinet_ok

    # JDocQA annotations
    ann_dir = EVAL_ROOT / "JDocQA" / "dataset" / "annotation_files"
    jdocqa_ann_ok = (ann_dir / "jdocqa_test_all.json").exists()
    status["jdocqa_annotations"] = jdocqa_ann_ok

    # JDocQA PDFs
    pdf_dir = EVAL_ROOT / "JDocQA" / "dataset" / "pdf_files"
    n_pdfs = len(list(pdf_dir.glob("*.pdf"))) if pdf_dir.exists() else 0
    status["jdocqa_pdfs"] = n_pdfs > 0
    status["jdocqa_pdf_count"] = n_pdfs

    # JP_Harness (bundled)
    harness_dir = EVAL_ROOT / "JP_Harness" / "jlm_fin_eval" / "datasets"
    harness_tasks = {
        "cma_basics": harness_dir / "cma_basics" / "data.json",
        "fp2": harness_dir / "fp2" / "data.json",
        "security_sales_1": harness_dir / "security_sales_1" / "data.json",
        "cpa_audit": harness_dir / "cpa" / "CPA_AUDIT.xlsx",
        "chabsa": harness_dir / "chabsa" / "chABSA-dataset",
    }
    for task, path in harness_tasks.items():
        status[f"jp_harness_{task}"] = path.exists()

    return status


def print_status():
    """Print dataset availability status."""
    status = verify_datasets()

    print("\n" + "=" * 60)
    print("Dataset Availability Status")
    print("=" * 60)

    sections = [
        ("EDINET-Bench", [("edinet", "All tasks (fraud/earnings/industry)")]),
        ("JDocQA", [
            ("jdocqa_annotations", "Annotation files"),
            ("jdocqa_pdfs", f"PDF files ({status.get('jdocqa_pdf_count', 0)} files)"),
        ]),
        ("JP_Harness", [
            ("jp_harness_cma_basics", "CMA Basics"),
            ("jp_harness_fp2", "FP2"),
            ("jp_harness_security_sales_1", "Security Sales 1"),
            ("jp_harness_cpa_audit", "CPA Audit"),
            ("jp_harness_chabsa", "chABSA"),
        ]),
        ("GSM8K / MGSM", []),
    ]

    for section_name, items in sections:
        print(f"\n  {section_name}:")
        if not items:
            print(f"    Auto-downloaded via HuggingFace datasets (cached)")
            continue
        for key, label in items:
            ok = status.get(key, False)
            mark = "OK" if ok else "MISSING"
            print(f"    [{mark:>7}] {label}")

    print("\n" + "=" * 60)

    missing = [k for k, v in status.items() if not v and k != "jdocqa_pdf_count"]
    if missing:
        print(f"\nMissing datasets: {', '.join(missing)}")
        print("Run: python eval/download_datasets.py")
    else:
        print("\nAll datasets available!")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Download evaluation datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all", "edinet", "jdocqa", "jdocqa_ann", "jdocqa_pdf", "gsm8k", "mgsm", "status"],
        help="Which dataset to download",
    )
    parser.add_argument("--cache_dir", type=str, default=None, help="HuggingFace cache directory")
    parser.add_argument("--force", action="store_true", help="Force re-download even if files exist")
    args = parser.parse_args()

    if args.dataset == "status":
        print_status()
        return

    target = args.dataset

    if target in ("all", "edinet"):
        download_edinet(cache_dir=args.cache_dir, force=args.force)

    if target in ("all", "jdocqa", "jdocqa_ann"):
        download_jdocqa_annotations(cache_dir=args.cache_dir, force=args.force)

    if target in ("all", "jdocqa", "jdocqa_pdf"):
        download_jdocqa_pdfs(cache_dir=args.cache_dir, force=args.force)

    if target in ("all", "gsm8k"):
        download_gsm8k(cache_dir=args.cache_dir)

    if target in ("all", "mgsm"):
        download_mgsm(cache_dir=args.cache_dir)

    print_status()


if __name__ == "__main__":
    main()
