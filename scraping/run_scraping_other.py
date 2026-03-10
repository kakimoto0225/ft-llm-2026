#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_scraping_other.py - Phase 1 Scraping: Other PDFs (Two-Stage Pipeline)

This script orchestrates the full scraping pipeline:
1. First runs run_all_scrapers.py to download specified PDFs via individual scrapers
2. Then runs run_task2_other.py to download other PDFs (with duplicate detection)

The duplicate detection ensures that PDFs already downloaded by run_all_scrapers.py
are automatically skipped in the second stage.

ABCI Usage:
    # Interactive job
    qrsh -g YOUR_GROUP -l rt_C.small=1 -l h_rt=4:00:00
    source /etc/profile.d/modules.sh
    module load python/3.10
    cd $SGE_O_WORKDIR
    python scripts/phase1_scraping/run_scraping_other.py

    # Batch job
    qsub -g YOUR_GROUP scripts/abci_jobs/job_scraping_other.sh

Output:
    Stage 1: Individual scraper outputs (e.g., ./mof_tax_reform/, ./fsa_gijiroku/)
    Stage 2: ./pdf_downloads/other_pdfs/{agency}/
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Add 1_scraping directory to path for local imports
SCRAPING_DIR = Path(__file__).parent
PROJECT_ROOT = SCRAPING_DIR.parent
sys.path.insert(0, str(SCRAPING_DIR))


def get_abci_config():
    """Get ABCI-specific configuration from environment variables."""
    scratch_dir = os.environ.get('SGE_LOCALDIR', '/tmp')
    group_dir = os.environ.get('SGE_O_WORKDIR', str(SCRAPING_DIR))

    return {
        'scratch_dir': Path(scratch_dir),
        'group_dir': Path(group_dir),
        'output_dir': Path(group_dir) / 'data' / 'pdf_downloads' / 'other_pdfs',
        'temp_dir': Path(scratch_dir) / 'pdf_temp',
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1 Scraping: Two-stage pipeline (run_all_scrapers + run_task2_other)"
    )
    parser.add_argument(
        "--site",
        choices=["CAO", "FSA", "MOF", "all"],
        default="all",
        help="Site to scrape (default: all)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for other PDFs (default: ./pdf_downloads/other_pdfs)"
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Maximum crawl depth for Stage 2 (default: 10)"
    )
    parser.add_argument(
        "--max-urls",
        type=int,
        default=None,
        help="Maximum URLs to process in Stage 2 (for testing)"
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=50,
        help="Maximum concurrent downloads (default: 50)"
    )
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help="Skip Stage 1 (run_all_scrapers.py), only run Stage 2"
    )
    parser.add_argument(
        "--skip-stage2",
        action="store_true",
        help="Skip Stage 2 (run_task2_other.py), only run Stage 1"
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Only collect URLs in Stage 2, don't download"
    )
    parser.add_argument(
        "--save-urls",
        type=Path,
        default=None,
        help="Save collected URLs to JSON file"
    )
    parser.add_argument(
        "--save-skip-log",
        type=Path,
        default=None,
        help="Save log of skipped files to JSON file"
    )
    parser.add_argument(
        "--abci-mode",
        action="store_true",
        help="Use ABCI-specific paths and settings"
    )
    return parser.parse_args()


def run_stage1_all_scrapers() -> bool:
    """
    Stage 1: Run run_all_scrapers.py to download specified PDFs.

    Returns:
        True if successful, False otherwise
    """
    print()
    print("=" * 70)
    print(" STAGE 1: Running run_all_scrapers.py")
    print(" (Download specified PDFs via individual MOF/FSA/CAO scrapers)")
    print("=" * 70)
    print()

    scraper_script = SCRAPING_DIR / "run_all_scrapers.py"

    if not scraper_script.exists():
        print(f"ERROR: {scraper_script} not found")
        return False

    # Set environment for proper UTF-8 encoding
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-u", str(scraper_script)],
            cwd=SCRAPING_DIR,
            env=env,
            encoding="utf-8",
            errors="replace",
            # No timeout - let the job run until completion
        )

        if result.returncode == 0:
            print()
            print("=" * 70)
            print(" STAGE 1 COMPLETED SUCCESSFULLY")
            print("=" * 70)
            return True
        else:
            print()
            print("=" * 70)
            print(f" STAGE 1 FAILED (exit code: {result.returncode})")
            print("=" * 70)
            return False

    except Exception as e:
        print()
        print("=" * 70)
        print(f" STAGE 1 ERROR: {e}")
        print("=" * 70)
        return False


def run_stage2_other_pdfs(args) -> bool:
    """
    Stage 2: Run run_task2_other.py to download other PDFs.

    This script has duplicate detection built-in, so it will automatically
    skip PDFs that were already downloaded in Stage 1.

    Returns:
        True if successful, False otherwise
    """
    print()
    print("=" * 70)
    print(" STAGE 2: Running run_task2_other.py")
    print(" (Download other PDFs with duplicate detection)")
    print("=" * 70)
    print()

    task2_script = SCRAPING_DIR / "run_task2_other.py"

    if not task2_script.exists():
        print(f"ERROR: {task2_script} not found")
        return False

    # Build command arguments
    cmd = [sys.executable, "-X", "utf8", "-u", str(task2_script)]

    if args.site != "all":
        cmd.extend(["--site", args.site])

    if args.output_dir:
        cmd.extend(["--output-dir", str(args.output_dir)])

    cmd.extend(["--max-depth", str(args.max_depth)])
    cmd.extend(["--max-concurrent", str(args.max_concurrent)])

    if args.max_urls:
        cmd.extend(["--max-urls", str(args.max_urls)])

    if args.collect_only:
        cmd.append("--collect-only")

    if args.save_urls:
        cmd.extend(["--save-urls", str(args.save_urls)])

    if args.save_skip_log:
        cmd.extend(["--save-skip-log", str(args.save_skip_log)])

    # Set environment for proper UTF-8 encoding
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    print(f"Command: {' '.join(cmd)}")
    print()

    try:
        result = subprocess.run(
            cmd,
            cwd=SCRAPING_DIR,
            env=env,
            encoding="utf-8",
            errors="replace",
            # No timeout - let the job run until completion
        )

        if result.returncode == 0:
            print()
            print("=" * 70)
            print(" STAGE 2 COMPLETED SUCCESSFULLY")
            print("=" * 70)
            return True
        else:
            print()
            print("=" * 70)
            print(f" STAGE 2 FAILED (exit code: {result.returncode})")
            print("=" * 70)
            return False

    except Exception as e:
        print()
        print("=" * 70)
        print(f" STAGE 2 ERROR: {e}")
        print("=" * 70)
        return False


def main():
    args = parse_args()

    start_time = datetime.now()

    print("=" * 70)
    print(" Phase 1 Scraping: Two-Stage Pipeline")
    print("=" * 70)
    print(f" Stage 1: run_all_scrapers.py (specified PDFs)")
    print(f" Stage 2: run_task2_other.py (other PDFs with duplicate detection)")
    print("=" * 70)
    print(f" Site:            {args.site}")
    print(f" Max depth:       {args.max_depth}")
    print(f" Max concurrent:  {args.max_concurrent}")
    print(f" Skip Stage 1:    {args.skip_stage1}")
    print(f" Skip Stage 2:    {args.skip_stage2}")
    if args.abci_mode:
        print(" Mode:            ABCI")
    print("=" * 70)

    stage1_success = True
    stage2_success = True

    # Stage 1: Run individual scrapers
    if not args.skip_stage1:
        stage1_success = run_stage1_all_scrapers()
        if not stage1_success:
            print("\nWARNING: Stage 1 had issues, but continuing to Stage 2...")

    # Stage 2: Run other PDF scraping with duplicate detection
    if not args.skip_stage2:
        stage2_success = run_stage2_other_pdfs(args)

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # Final Summary
    print()
    print("=" * 70)
    print(" FULL PIPELINE SUMMARY")
    print("=" * 70)
    print(f" Stage 1 (run_all_scrapers.py):  {'SUCCESS' if stage1_success else 'FAILED'}" +
          (" (skipped)" if args.skip_stage1 else ""))
    print(f" Stage 2 (run_task2_other.py):   {'SUCCESS' if stage2_success else 'FAILED'}" +
          (" (skipped)" if args.skip_stage2 else ""))
    print(f" Total duration:                 {duration:.1f} seconds ({duration/60:.1f} minutes)")
    print("=" * 70)

    # Return exit code
    if stage1_success and stage2_success:
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
