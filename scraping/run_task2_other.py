#!/usr/bin/env python
"""
Task 2: Download OTHER PDFs from CAO/FSA/MOF websites.

This script crawls the entire CAO, FSA, MOF government websites to find
ALL PDF files, then downloads only those NOT already captured in Task 1
or by individual scrapers (run_all_scrapers.py).

Duplicate Detection:
- Scans existing PDF directories (specified_pdfs, individual scraper outputs)
- Compares filenames to avoid downloading same files twice
- Optionally compares URLs from exclude file
- Logs all skipped files with reasons

Output: ./pdf_downloads/other_pdfs/
        ./pdf_downloads/other_pdfs/{agency}/

Usage:
    python run_task2_other.py                         # Run all sites
    python run_task2_other.py --site CAO              # Run CAO only
    python run_task2_other.py --exclude-file task1_urls.json  # Exclude Task 1 PDFs
    python run_task2_other.py --max-depth 3           # Deeper crawl
    python run_task2_other.py --collect-only          # Only collect URLs
    python run_task2_other.py --save-skip-log skip_log.json  # Save skipped files log
    python run_task2_other.py --skip-filename-check   # Only use URL-based exclusion
"""

import argparse
import asyncio
import gc
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Optional
from urllib.parse import urljoin, urlparse

sys.path.insert(0, str(Path(__file__).parent))

from core.config import DownloadConfig
from core.downloader import PDFDownloader
from core.duplicate_detector import DuplicateDetector, create_detector_for_task2

try:
    import aiohttp
    from aiohttp import ClientTimeout, TCPConnector
    from bs4 import BeautifulSoup
    ASYNC_AVAILABLE = True
except ImportError:
    ASYNC_AVAILABLE = False

try:
    import aiometer
    AIOMETER_AVAILABLE = True
except ImportError:
    AIOMETER_AVAILABLE = False


# Root pages to start broad crawling for each agency
BROAD_CRAWL_SEEDS = {
    "CAO": [
        # Cabinet Office main sites
        "https://www.cao.go.jp/",
        "https://www5.cao.go.jp/",
        "https://www8.cao.go.jp/",
        # ESRI (Economic and Social Research Institute)
        "https://www.esri.cao.go.jp/",
        # Specific high-value directories
        "https://www.cao.go.jp/zei-cho/",
        "https://www5.cao.go.jp/keizai-shimon/",
        "https://www5.cao.go.jp/keizai3/",
        "https://www8.cao.go.jp/kisei-kaikaku/",
        "https://www8.cao.go.jp/pfi/",
    ],
    "FSA": [
        # Financial Services Agency
        "https://www.fsa.go.jp/",
        "https://www.fsa.go.jp/policy/",
        "https://www.fsa.go.jp/news/",
        "https://www.fsa.go.jp/singi/",
        "https://www.fsa.go.jp/sesc/",
        "https://www.fsa.go.jp/common/",
    ],
    "MOF": [
        # Ministry of Finance
        "https://www.mof.go.jp/",
        "https://www.mof.go.jp/policy/",
        "https://www.mof.go.jp/tax_policy/",
        "https://www.mof.go.jp/jgbs/",
        "https://www.mof.go.jp/filp/",
        # Budget Bureau
        "https://www.bb.mof.go.jp/",
    ],
}

# Domain filters for each agency
DOMAIN_FILTERS = {
    "CAO": ["cao.go.jp"],
    "FSA": ["fsa.go.jp"],
    "MOF": ["mof.go.jp"],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Task 2: Download OTHER PDFs from CAO/FSA/MOF websites"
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
        default=Path("./pdf_downloads/other_pdfs"),
        help="Output directory for other PDFs (default: ./pdf_downloads/other_pdfs)"
    )
    parser.add_argument(
        "--exclude-file",
        type=Path,
        default=None,
        help="JSON file with URLs to exclude (from Task 1)"
    )
    parser.add_argument(
        "--exclude-dir",
        type=Path,
        default=Path("./pdf_downloads/specified_pdfs"),
        help="Directory with Task 1 PDFs to exclude (default: ./pdf_downloads/specified_pdfs)"
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Maximum crawl depth (default: 10)"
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
        default=100,
        help="Maximum concurrent downloads (default: 100)"
    )
    parser.add_argument(
        "--requests-per-second",
        type=float,
        default=20.0,
        help="Requests per second per site (default: 20)"
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Only collect URLs, don't download"
    )
    parser.add_argument(
        "--save-urls",
        type=Path,
        default=None,
        help="Save collected URLs to JSON file"
    )
    parser.add_argument(
        "--load-urls",
        type=Path,
        default=None,
        help="Load URLs from JSON file (skip collection)"
    )
    parser.add_argument(
        "--save-skip-log",
        type=Path,
        default=None,
        help="Save log of skipped files to JSON file"
    )
    parser.add_argument(
        "--skip-filename-check",
        action="store_true",
        help="Skip filename-based duplicate detection (only use URL check)"
    )
    return parser.parse_args()


def load_exclude_urls(exclude_file: Optional[Path], exclude_dir: Optional[Path]) -> Set[str]:
    """Load URLs to exclude from Task 1. (Legacy function for backward compatibility)"""
    exclude_urls = set()

    # Load from JSON file
    if exclude_file and exclude_file.exists():
        print(f"Loading exclude URLs from {exclude_file}")
        with open(exclude_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if "all_urls" in data:
            for item in data["all_urls"]:
                if isinstance(item, dict):
                    exclude_urls.add(item.get("url", ""))
                else:
                    exclude_urls.add(item)
        print(f"  Loaded {len(exclude_urls)} URLs to exclude")

    return exclude_urls


def create_duplicate_detector(
    exclude_file: Optional[Path],
    exclude_dir: Optional[Path],
    output_dir: Path,
) -> DuplicateDetector:
    """
    Create and configure a DuplicateDetector for Task 2.

    Scans multiple directories for existing PDFs:
    - The exclude_dir (default: ./pdf_downloads/specified_pdfs)
    - The output_dir (to avoid re-downloading own files)
    - Individual scraper output directories from run_all_scrapers.py

    Args:
        exclude_file: JSON file with URLs to exclude
        exclude_dir: Directory with Task 1 PDFs to exclude
        output_dir: Output directory for this script

    Returns:
        Configured DuplicateDetector
    """
    print("\n[Duplicate Detection] Initializing...")
    print("-" * 50)

    detector = DuplicateDetector(log_skipped=True)

    # Directories to scan for existing PDFs
    dirs_to_scan = []

    # Add exclude_dir (Task 1 output)
    if exclude_dir:
        dirs_to_scan.append(exclude_dir)

    # Add output_dir (avoid re-downloading own files)
    if output_dir:
        dirs_to_scan.append(output_dir)

    # Add individual scraper output directories (from run_all_scrapers.py)
    # These are typically created in the scrapers/ folder or project root
    scraper_output_dirs = [
        # MOF scrapers (new layout under scrapers/mof)
        Path("./scrapers/mof/mof_tax_reform"),
        Path("./scrapers/mof/mof_filp"),
        Path("./scrapers/mof/mof_debt_management_reports"),
        Path("./scrapers/mof/mof_yosan"),
        Path("./mof_tax_reform"),
        Path("./mof_filp"),
        Path("./mof_debt_management_reports"),
        Path("./mof_yosan"),
        # FSA scrapers (new layout under scrapers/fsa)
        Path("./scrapers/fsa/fsa_gijiroku"),
        Path("./scrapers/fsa/fsa_tosin"),
        Path("./scrapers/fsa/fsa_lawguide"),
        Path("./scrapers/fsa/fsa_reports"),
        Path("./scrapers/fsa/fsa_kyousou"),
        Path("./scrapers/fsa/fsa_news"),
        Path("./scrapers/fsa/fsa_sesc"),
        Path("./fsa_gijiroku"),
        Path("./fsa_tosin"),
        Path("./fsa_lawguide"),
        Path("./fsa_reports"),
        Path("./fsa_kyousou"),
        Path("./fsa_news"),
        Path("./fsa_sesc"),
        # CAO scrapers (new layout under scrapers/cao)
        Path("./scrapers/cao/cao_getsurei"),
        Path("./scrapers/cao/cao_shimon"),
        Path("./scrapers/cao/cao_watcher"),
        Path("./scrapers/cao/cao_whitepaper"),
        Path("./scrapers/cao/esri_di"),
        Path("./scrapers/cao/cao_esri"),
        Path("./scrapers/cao/cao_esri_bun"),
        Path("./scrapers/cao/cao_esri_discus"),
        Path("./scrapers/cao/cao_esri_rnote"),
        Path("./scrapers/cao/cao_hotline"),
        Path("./scrapers/cao/cao_kisei"),
        Path("./scrapers/cao/cao_pfi"),
        Path("./scrapers/cao/cao_zeicho"),
        Path("./cao_getsurei"),
        Path("./cao_shimon"),
        Path("./cao_watcher"),
        Path("./cao_whitepaper"),
        Path("./esri_di"),
        Path("./cao_esri"),
        Path("./cao_esri_bun"),
        Path("./cao_esri_discus"),
        Path("./cao_esri_rnote"),
        Path("./cao_hotline"),
        Path("./cao_kisei"),
        Path("./cao_pfi"),
        Path("./cao_zeicho"),
    ]
    dirs_to_scan.extend(scraper_output_dirs)

    # Scan all directories
    total_files = 0
    scanned_count = 0
    for directory in dirs_to_scan:
        if directory and directory.exists():
            count = detector.add_directory(directory)
            if count > 0:
                print(f"  Scanned {directory}: {count:,} PDFs")
                total_files += count
                scanned_count += 1

    # Load URLs from exclude file
    if exclude_file and exclude_file.exists():
        url_count = detector.add_urls_from_file(exclude_file)
        print(f"  Loaded {url_count:,} URLs from {exclude_file}")

    print(f"\n  Total: {total_files:,} existing PDFs found in {scanned_count} directories")
    detector.print_stats()
    print("-" * 50)

    return detector


async def crawl_for_pdfs(
    session: "aiohttp.ClientSession",
    seed_urls: List[str],
    domain_filters: List[str],
    max_depth: int,
    max_concurrent: int,
    exclude_urls: Set[str],
) -> Set[str]:
    """
    Crawl from seed URLs to find all PDF links.
    """
    all_pdf_urls: Set[str] = set()
    visited_pages: Set[str] = set()
    current_level: Set[str] = set(seed_urls)

    semaphore = asyncio.Semaphore(max_concurrent)

    async def fetch_page(url: str) -> tuple:
        """Fetch a page and extract PDF links and HTML links."""
        pdf_urls = set()
        html_links = set()

        async with semaphore:
            await asyncio.sleep(0.05)  # Rate limiting

            try:
                async with session.get(url, allow_redirects=True) as response:
                    if response.status == 404:
                        return pdf_urls, html_links
                    if response.status >= 400:
                        return pdf_urls, html_links

                    content_type = response.headers.get('Content-Type', '')
                    if 'text/html' not in content_type and 'application/xhtml' not in content_type:
                        return pdf_urls, html_links

                    if 'shift_jis' in content_type.lower():
                        encoding = 'shift_jis'
                    else:
                        encoding = response.charset or 'utf-8'

                    try:
                        text = await response.text(encoding=encoding)
                    except UnicodeDecodeError:
                        raw = await response.read()
                        text = raw.decode('utf-8', errors='replace')

                soup = BeautifulSoup(text, 'html.parser')

                for a_tag in soup.find_all('a', href=True):
                    href = a_tag['href']
                    abs_url = urljoin(url, href)
                    parsed = urlparse(abs_url)
                    abs_url = parsed._replace(fragment='').geturl()

                    # Check domain filter
                    domain_ok = any(d in parsed.netloc for d in domain_filters)
                    if not domain_ok:
                        continue

                    if not parsed.scheme.startswith('http'):
                        continue

                    path_lower = parsed.path.lower()
                    if path_lower.endswith('.pdf'):
                        pdf_urls.add(abs_url)
                    elif path_lower.endswith(('.html', '.htm', '/')):
                        html_links.add(abs_url)

            except asyncio.TimeoutError:
                pass
            except aiohttp.ClientError:
                pass
            except Exception:
                pass

        return pdf_urls, html_links

    for depth in range(max_depth):
        to_visit = current_level - visited_pages
        if not to_visit:
            break

        print(f"  Depth {depth + 1}: Scanning {len(to_visit)} pages...")

        tasks = [fetch_page(url) for url in to_visit]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        next_level: Set[str] = set()
        new_pdfs = 0

        for url, result in zip(to_visit, results):
            visited_pages.add(url)
            if isinstance(result, tuple):
                pdf_urls, html_links = result
                # Exclude Task 1 URLs
                new_urls = pdf_urls - exclude_urls - all_pdf_urls
                new_pdfs += len(new_urls)
                all_pdf_urls.update(new_urls)
                next_level.update(html_links)

        print(f"    Found {new_pdfs} new PDFs (total: {len(all_pdf_urls)})")
        current_level = next_level
        
        # Memory management: run garbage collection every few depths
        if depth % 2 == 1:
            gc.collect()

    return all_pdf_urls


async def main():
    args = parse_args()

    print("=" * 70)
    print(" Task 2: Download OTHER PDFs from Government Websites")
    print(" (PDFs NOT specified in CAO/FSA/MOF scraper configurations)")
    print("=" * 70)
    print(f" Site:            {args.site}")
    print(f" Output:          {args.output_dir}")
    print(f" Max depth:       {args.max_depth}")
    print(f" Max concurrent:  {args.max_concurrent}")
    print(f" Filename check:  {'disabled' if args.skip_filename_check else 'enabled'}")
    print("=" * 70)
    print()

    # Initialize duplicate detector (scans existing PDF directories)
    detector = create_duplicate_detector(
        exclude_file=args.exclude_file,
        exclude_dir=args.exclude_dir,
        output_dir=args.output_dir,
    )

    # Load exclude URLs from Task 1 (for crawling phase - URL-based exclusion)
    exclude_urls = load_exclude_urls(args.exclude_file, args.exclude_dir)

    # Select sites
    if args.site == "all":
        sites = ["CAO", "FSA", "MOF"]
    else:
        sites = [args.site]

    all_pdf_urls: Dict[str, Set[str]] = {}

    # Load URLs from file if provided
    if args.load_urls and args.load_urls.exists():
        print(f"\nLoading URLs from {args.load_urls}")
        with open(args.load_urls, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for agency in sites:
            if agency in data.get("by_agency", {}):
                all_pdf_urls[agency] = set(data["by_agency"][agency])
        print(f"Loaded {sum(len(v) for v in all_pdf_urls.values())} URLs")
    else:
        # Step 1: Crawl to collect URLs
        print("[Step 1] Crawling websites for PDF URLs...")
        print("-" * 50)

        connector = TCPConnector(limit=args.max_concurrent, limit_per_host=20)
        timeout = ClientTimeout(connect=30, total=120)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers=headers,
        ) as session:
            for agency in sites:
                print(f"\n{agency}:")
                seed_urls = BROAD_CRAWL_SEEDS.get(agency, [])
                domain_filters = DOMAIN_FILTERS.get(agency, [])

                pdf_urls = await crawl_for_pdfs(
                    session=session,
                    seed_urls=seed_urls,
                    domain_filters=domain_filters,
                    max_depth=args.max_depth,
                    max_concurrent=args.max_concurrent,
                    exclude_urls=exclude_urls,
                )

                all_pdf_urls[agency] = pdf_urls
                print(f"  Total for {agency}: {len(pdf_urls)} PDFs")

    total_pdfs = sum(len(v) for v in all_pdf_urls.values())
    print(f"\n{'='*50}")
    print(f"Total OTHER PDFs found: {total_pdfs:,}")
    print(f"{'='*50}")

    # Save URLs if requested
    if args.save_urls:
        print(f"\nSaving URLs to {args.save_urls}")
        args.save_urls.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_urls, 'w', encoding='utf-8') as f:
            json.dump({
                "task": "task2_other",
                "total_pdfs": total_pdfs,
                "by_agency": {k: list(v) for k, v in all_pdf_urls.items()},
            }, f, indent=2, ensure_ascii=False)

    if args.collect_only:
        print("\n[Collect-only mode] Exiting without downloading")
        return

    # Flatten URLs for download
    all_urls_flat = []
    for agency, urls in all_pdf_urls.items():
        for url in urls:
            all_urls_flat.append({"url": url, "agency": agency})

    # Apply max-urls limit
    if args.max_urls and args.max_urls < len(all_urls_flat):
        print(f"\nLimiting to first {args.max_urls:,} URLs (testing mode)")
        all_urls_flat = all_urls_flat[:args.max_urls]

    # Step 2: Filter duplicates using filename-based detection
    print()
    print("[Step 2] Filtering duplicates (filename-based)...")
    print("-" * 50)

    check_filename = not args.skip_filename_check
    filtered_urls_flat = []
    pre_filter_skipped = 0

    for item in all_urls_flat:
        url = item["url"]
        is_dup, reason = detector.is_duplicate(
            url,
            check_filename=check_filename,
            check_url=True,
        )
        if is_dup:
            pre_filter_skipped += 1
        else:
            filtered_urls_flat.append(item)

    print(f"  Pre-download filtering: {pre_filter_skipped:,} duplicates skipped")
    print(f"  Remaining URLs to download: {len(filtered_urls_flat):,}")

    if pre_filter_skipped > 0:
        print(f"\n  [Skipped files by reason]:")
        skip_log = detector.get_skip_log()
        reason_counts: Dict[str, int] = {}
        for entry in skip_log:
            reason = entry.get("reason", "unknown")
            # Simplify reason for grouping
            if "filename" in reason:
                key = "filename already exists"
            elif "URL" in reason:
                key = "URL already known"
            else:
                key = reason
            reason_counts[key] = reason_counts.get(key, 0) + 1
        for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
            print(f"    - {reason}: {count:,}")

    # Step 3: Download PDFs
    print()
    print("[Step 3] Downloading OTHER PDFs...")
    print("-" * 50)

    if not filtered_urls_flat:
        print("  No new PDFs to download (all duplicates)")
        # Save skip log if requested
        if args.save_skip_log:
            detector.save_skip_log(args.save_skip_log)
            print(f"  Skip log saved to {args.save_skip_log}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = DownloadConfig(
        output_dir=args.output_dir,
        max_concurrent_downloads=args.max_concurrent,
    )

    for site_config in config.sites.values():
        site_config.requests_per_second = args.requests_per_second

    start_time = datetime.now()

    # Group by agency for organized output
    urls_by_agency = {}
    for item in filtered_urls_flat:
        agency = item["agency"]
        if agency not in urls_by_agency:
            urls_by_agency[agency] = []
        urls_by_agency[agency].append(item["url"])

    total_success = 0
    total_skipped = 0
    total_failed = 0

    async with PDFDownloader(config) as downloader:
        for agency, urls in urls_by_agency.items():
            agency_path = args.output_dir / agency
            agency_path.mkdir(parents=True, exist_ok=True)

            print(f"\n  Downloading {agency}/ ({len(urls)} files)...")

            downloader.config.output_dir = agency_path

            results = await downloader.download_all(
                urls=urls,
                max_concurrent=args.max_concurrent,
            )

            success = sum(1 for r in results if r.success and not r.skipped)
            skipped = sum(1 for r in results if r.skipped)
            failed = sum(1 for r in results if not r.success)

            total_success += success
            total_skipped += skipped
            total_failed += failed

            print(f"    Downloaded: {success}, Skipped: {skipped}, Failed: {failed}")

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # Save skip log if requested
    if args.save_skip_log:
        detector.save_skip_log(args.save_skip_log)
        print(f"\nSkip log saved to {args.save_skip_log}")

    # Summary
    print()
    print("=" * 70)
    print(" TASK 2 SUMMARY - OTHER PDFs")
    print("=" * 70)
    print(f" Total URLs found:           {len(all_urls_flat):,}")
    print(f" Pre-filter skipped:         {pre_filter_skipped:,} (duplicate filename/URL)")
    print(f" URLs after filtering:       {len(filtered_urls_flat):,}")
    print(f" Downloaded (new):           {total_success:,}")
    print(f" Skipped (downloader):       {total_skipped:,} (already in output)")
    print(f" Failed:                     {total_failed:,}")
    print(f" Duration:                   {duration:.1f} seconds")
    print(f" Output dir:                 {args.output_dir}")
    print("=" * 70)
    print()
    print(" Skip breakdown:")
    print(f"   - By filename match (Task 1/other scrapers): {pre_filter_skipped:,}")
    print(f"   - By downloader (already in output dir):     {total_skipped:,}")
    print(f"   - Total skipped:                             {pre_filter_skipped + total_skipped:,}")
    print("=" * 70)


if __name__ == "__main__":
    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        print("Using uvloop for improved performance")
    except ImportError:
        pass

    asyncio.run(main())
