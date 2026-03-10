#!/usr/bin/env python
"""
Task 1: Download PDFs from URLs specified in CAO/FSA/MOF folders.

This script downloads PDFs ONLY from the specific seed URLs defined in all_urls.py.
These are the "specified" PDFs that have been explicitly targeted by the scrapers.

Output: ./pdf_downloads/specified_pdfs/
        ./pdf_downloads/specified_pdfs/{agency}/{scraper_name}/

Usage:
    python run_task1_specified.py                     # Run all sites
    python run_task1_specified.py --site CAO          # Run CAO only
    python run_task1_specified.py --max-urls 100      # Limit for testing
    python run_task1_specified.py --list-only         # Only list URLs, don't download
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set

sys.path.insert(0, str(Path(__file__).parent))

from core.config import DownloadConfig
from core.downloader import PDFDownloader
from core.all_urls import (
    ALL_SCRAPERS,
    CAO_SCRAPERS,
    FSA_SCRAPERS,
    MOF_SCRAPERS,
    ScraperConfig,
)

try:
    import aiohttp
    from aiohttp import ClientTimeout, TCPConnector
    from bs4 import BeautifulSoup
    ASYNC_AVAILABLE = True
except ImportError:
    ASYNC_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Task 1: Download PDFs from specified URLs in CAO/FSA/MOF folders"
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
        default=Path("./pdf_downloads/specified_pdfs"),
        help="Output directory for specified PDFs (default: ./pdf_downloads/specified_pdfs)"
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
        "--max-depth",
        type=int,
        default=10,
        help="Maximum crawl depth from seed URLs (default: 10)"
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Only list/collect URLs, don't download"
    )
    parser.add_argument(
        "--save-urls",
        type=Path,
        default=None,
        help="Save collected URLs to JSON file"
    )
    return parser.parse_args()


from urllib.parse import urljoin, urlparse


async def collect_pdf_urls_from_page(
    session: "aiohttp.ClientSession",
    page_url: str,
    domain_filter: str,
) -> tuple:
    """Collect PDF URLs and HTML links from a single page."""
    pdf_urls = set()
    html_links = set()

    try:
        async with session.get(page_url, allow_redirects=True) as response:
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
            abs_url = urljoin(page_url, href)
            parsed = urlparse(abs_url)
            abs_url = parsed._replace(fragment='').geturl()

            if domain_filter and domain_filter not in parsed.netloc:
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
    except Exception as e:
        print(f"  Warning: Error fetching {page_url}: {e}")

    return pdf_urls, html_links


async def collect_specified_urls(
    scrapers: Dict[str, ScraperConfig],
    agency: str,
    max_concurrent: int = 50,
    max_depth: int = 10,
) -> Dict[str, List[str]]:
    """
    Collect PDF URLs from specified seed URLs with deep crawling.
    Follows HTML links up to max_depth levels.
    """
    results = {}

    connector = TCPConnector(limit=max_concurrent, limit_per_host=20)
    timeout = ClientTimeout(connect=30, total=120)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
        headers=headers,
    ) as session:
        for scraper_name, config in scrapers.items():
            print(f"\n  [{agency}] {scraper_name}: {config.description}")
            print(f"    Seed URLs: {len(config.seed_urls)}, Max Depth: {max_depth}")

            all_pdfs: Set[str] = set()
            visited_pages: Set[str] = set()
            current_level: Set[str] = set(config.seed_urls)

            semaphore = asyncio.Semaphore(max_concurrent)

            async def fetch_with_sem(url: str) -> tuple:
                async with semaphore:
                    await asyncio.sleep(0.05)  # Rate limiting
                    return await collect_pdf_urls_from_page(
                        session, url, config.domain_filter
                    )

            for depth in range(max_depth):
                to_visit = current_level - visited_pages
                if not to_visit:
                    break

                print(f"    Depth {depth + 1}: Scanning {len(to_visit)} pages...")

                tasks = [fetch_with_sem(url) for url in to_visit]
                page_results = await asyncio.gather(*tasks, return_exceptions=True)

                next_level: Set[str] = set()
                new_pdfs = 0

                for url, result in zip(to_visit, page_results):
                    visited_pages.add(url)
                    if isinstance(result, tuple):
                        pdf_urls, html_links = result
                        new_urls = pdf_urls - all_pdfs
                        new_pdfs += len(new_urls)
                        all_pdfs.update(new_urls)
                        next_level.update(html_links)

                print(f"      Found {new_pdfs} new PDFs (total: {len(all_pdfs)})")
                current_level = next_level

            results[scraper_name] = {
                "save_dir": config.save_dir,
                "pdf_urls": list(all_pdfs),
                "count": len(all_pdfs),
            }
            print(f"    Total for {scraper_name}: {len(all_pdfs)} PDFs")

    return results


async def main():
    args = parse_args()

    print("=" * 70)
    print(" Task 1: Download PDFs from SPECIFIED URLs")
    print(" (URLs defined in CAO/FSA/MOF scraper configurations)")
    print("=" * 70)
    print(f" Site:            {args.site}")
    print(f" Output:          {args.output_dir}")
    print(f" Max concurrent:  {args.max_concurrent}")
    print(f" Max depth:       {args.max_depth}")
    print("=" * 70)
    print()

    # Select scrapers based on site
    if args.site == "all":
        scrapers_by_agency = {
            "CAO": CAO_SCRAPERS,
            "FSA": FSA_SCRAPERS,
            "MOF": MOF_SCRAPERS,
        }
    elif args.site == "CAO":
        scrapers_by_agency = {"CAO": CAO_SCRAPERS}
    elif args.site == "FSA":
        scrapers_by_agency = {"FSA": FSA_SCRAPERS}
    elif args.site == "MOF":
        scrapers_by_agency = {"MOF": MOF_SCRAPERS}

    # Step 1: Collect URLs from specified pages
    print("[Step 1] Collecting PDF URLs from specified seed pages...")
    print("-" * 50)

    all_results = {}
    total_pdfs = 0
    all_pdf_urls = []

    for agency, scrapers in scrapers_by_agency.items():
        print(f"\n{agency}:")
        results = await collect_specified_urls(
            scrapers, agency, args.max_concurrent, args.max_depth
        )
        all_results[agency] = results

        for scraper_name, data in results.items():
            total_pdfs += data["count"]
            for url in data["pdf_urls"]:
                all_pdf_urls.append({
                    "url": url,
                    "agency": agency,
                    "scraper": scraper_name,
                    "save_dir": data["save_dir"],
                })

    print(f"\n{'='*50}")
    print(f"Total specified PDFs found: {total_pdfs:,}")
    print(f"{'='*50}")

    # Save URLs if requested
    if args.save_urls:
        print(f"\nSaving URLs to {args.save_urls}")
        args.save_urls.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_urls, 'w', encoding='utf-8') as f:
            json.dump({
                "task": "task1_specified",
                "total_pdfs": total_pdfs,
                "by_agency": all_results,
                "all_urls": all_pdf_urls,
            }, f, indent=2, ensure_ascii=False)

    if args.list_only:
        print("\n[List-only mode] Exiting without downloading")
        return

    # Apply max-urls limit
    if args.max_urls and args.max_urls < len(all_pdf_urls):
        print(f"\nLimiting to first {args.max_urls:,} URLs (testing mode)")
        all_pdf_urls = all_pdf_urls[:args.max_urls]

    # Step 2: Download PDFs
    print()
    print("[Step 2] Downloading specified PDFs...")
    print("-" * 50)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = DownloadConfig(
        output_dir=args.output_dir,
        max_concurrent_downloads=args.max_concurrent,
    )

    for site_config in config.sites.values():
        site_config.requests_per_second = args.requests_per_second

    start_time = datetime.now()

    # Group URLs by save_dir for organized output
    urls_by_dir = {}
    for item in all_pdf_urls:
        save_subdir = f"{item['agency']}/{item['save_dir']}"
        if save_subdir not in urls_by_dir:
            urls_by_dir[save_subdir] = []
        urls_by_dir[save_subdir].append(item['url'])

    total_success = 0
    total_skipped = 0
    total_failed = 0

    async with PDFDownloader(config) as downloader:
        for save_subdir, urls in urls_by_dir.items():
            full_path = args.output_dir / save_subdir
            full_path.mkdir(parents=True, exist_ok=True)

            print(f"\n  Downloading to {save_subdir}/ ({len(urls)} files)...")

            # Update config output dir temporarily
            downloader.config.output_dir = full_path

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

    # Summary
    print()
    print("=" * 70)
    print(" TASK 1 SUMMARY - SPECIFIED PDFs")
    print("=" * 70)
    print(f" Total URLs:      {len(all_pdf_urls):,}")
    print(f" Downloaded:      {total_success:,}")
    print(f" Skipped:         {total_skipped:,} (already existed)")
    print(f" Failed:          {total_failed:,}")
    print(f" Duration:        {duration:.1f} seconds")
    print(f" Output dir:      {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        print("Using uvloop for improved performance")
    except ImportError:
        pass

    asyncio.run(main())
