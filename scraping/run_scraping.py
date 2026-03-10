#!/usr/bin/env python
"""
High-performance PDF scraper for Japanese government websites.

Optimized for dual Intel Xeon Platinum 8558 (96 cores, 192 threads).
Supports hundreds of thousands of PDF downloads with rate limiting.

Usage:
    python run_optimized.py                     # Run all sites
    python run_optimized.py --site FSA          # Run single site
    python run_optimized.py --max-urls 1000     # Limit URLs for testing
    python run_optimized.py --resume            # Resume interrupted download
    python run_optimized.py --collect-only      # Only collect URLs, don't download
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

# Add this directory to path for local imports
sys.path.insert(0, str(Path(__file__).parent))

from core.config import DownloadConfig
from core.downloader import PDFDownloader
from core.url_collector import collect_all_pdf_urls


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="High-performance PDF scraper for Japanese government websites"
    )

    parser.add_argument(
        "--site",
        choices=["FSA", "MOF", "CAO", "all"],
        default="all",
        help="Site to scrape (default: all)"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./pdf_downloads"),
        help="Output directory for PDFs (default: ./pdf_downloads)"
    )

    parser.add_argument(
        "--max-urls",
        type=int,
        default=None,
        help="Maximum URLs to process (for testing)"
    )

    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=192,
        help="Maximum concurrent downloads (default: 192)"
    )

    parser.add_argument(
        "--requests-per-second",
        type=float,
        default=30.0,
        help="Requests per second per site (default: 30)"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous state file"
    )

    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Only collect URLs, don't download"
    )

    parser.add_argument(
        "--urls-file",
        type=Path,
        default=None,
        help="Load URLs from JSON file instead of collecting"
    )

    parser.add_argument(
        "--save-urls",
        type=Path,
        default=None,
        help="Save collected URLs to JSON file"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without downloading"
    )

    return parser.parse_args()


async def main():
    """Main entry point."""
    args = parse_args()

    print("=" * 70)
    print(" High-Performance Government PDF Scraper")
    print(" Optimized for Intel Xeon Platinum 8558 x2 (192 threads)")
    print("=" * 70)
    print(f" Site:            {args.site}")
    print(f" Output:          {args.output_dir}")
    print(f" Max concurrent:  {args.max_concurrent}")
    print(f" Rate limit:      {args.requests_per_second}/sec per site")
    print("=" * 70)
    print()

    # Create configuration
    config = DownloadConfig(
        output_dir=args.output_dir,
        max_concurrent_downloads=args.max_concurrent,
        state_file=args.output_dir / ".download_state.json",
    )

    # Update rate limits if specified
    for site_config in config.sites.values():
        site_config.requests_per_second = args.requests_per_second

    # Ensure output directory exists
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Collect or load URLs
    print("[Step 1] Collecting PDF URLs...")
    print("-" * 50)

    if args.urls_file and args.urls_file.exists():
        print(f"Loading URLs from {args.urls_file}")
        with open(args.urls_file, 'r', encoding='utf-8') as f:
            url_data = json.load(f)
        all_urls = url_data.get("all_urls", [])
        print(f"Loaded {len(all_urls):,} URLs")
    else:
        sites = None if args.site == "all" else [args.site]
        url_data = await collect_all_pdf_urls(
            config=config,
            sites=sites,
            max_concurrent=50,
        )
        all_urls = url_data["all_urls"]

        # Save URLs if requested
        if args.save_urls:
            print(f"\nSaving URLs to {args.save_urls}")
            with open(args.save_urls, 'w', encoding='utf-8') as f:
                json.dump(url_data, f, indent=2, ensure_ascii=False)

    if args.collect_only:
        print("\n[Collect-only mode] Exiting without downloading")
        print(f"Total unique PDF URLs: {len(all_urls):,}")
        return

    # Apply max-urls limit if specified
    if args.max_urls and args.max_urls < len(all_urls):
        print(f"\nLimiting to first {args.max_urls:,} URLs (testing mode)")
        all_urls = all_urls[:args.max_urls]

    if args.dry_run:
        print("\n[Dry-run mode] Would download:")
        print(f"  Total URLs: {len(all_urls):,}")
        print(f"  Output dir: {args.output_dir}")
        print("\nFirst 10 URLs:")
        for url in all_urls[:10]:
            print(f"  - {url}")
        if len(all_urls) > 10:
            print(f"  ... and {len(all_urls) - 10:,} more")
        return

    # Step 2: Download PDFs
    print()
    print("[Step 2] Downloading PDFs...")
    print("-" * 50)

    start_time = datetime.now()

    async with PDFDownloader(config) as downloader:
        results = await downloader.download_all(
            urls=all_urls,
            max_concurrent=args.max_concurrent,
        )

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # Summary
    success_count = sum(1 for r in results if r.success and not r.skipped)
    skipped_count = sum(1 for r in results if r.skipped)
    failed_count = sum(1 for r in results if not r.success)
    total_bytes = sum(r.bytes_size for r in results if r.success)

    print()
    print("=" * 70)
    print(" FINAL SUMMARY")
    print("=" * 70)
    print(f" Total URLs:      {len(all_urls):,}")
    print(f" Downloaded:      {success_count:,}")
    print(f" Skipped:         {skipped_count:,} (already existed)")
    print(f" Failed:          {failed_count:,}")
    print(f" Total size:      {total_bytes / 1_000_000:.1f} MB")
    print(f" Duration:        {duration:.1f} seconds")
    print(f" Throughput:      {len(all_urls) / duration:.1f} files/sec")
    print(f" Output dir:      {args.output_dir}")
    print("=" * 70)

    # Save failed URLs for retry
    if failed_count > 0:
        failed_file = args.output_dir / "failed_urls.json"
        failed_urls = [r.url for r in results if not r.success]
        with open(failed_file, 'w', encoding='utf-8') as f:
            json.dump({"failed_urls": failed_urls, "count": len(failed_urls)}, f, indent=2)
        print(f"\nFailed URLs saved to {failed_file}")
        print("To retry: python run_optimized.py --urls-file failed_urls.json")


if __name__ == "__main__":
    # Use uvloop on Linux for better performance
    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        print("Using uvloop for improved performance")
    except ImportError:
        pass

    asyncio.run(main())
