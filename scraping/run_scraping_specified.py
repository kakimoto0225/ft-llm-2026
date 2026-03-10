#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_scraping_specified.py - Phase 1 Scraping: Specified PDFs

Generates PDF data for use in Phase 2 (domain-specific QA fine-tuning).
Downloads PDFs from specified URLs in CAO/FSA/MOF scraper configurations.

ABCI Usage:
    # Interactive job
    qrsh -g YOUR_GROUP -l rt_C.small=1 -l h_rt=2:00:00
    source /etc/profile.d/modules.sh
    module load python/3.10
    cd $SGE_O_WORKDIR
    python scripts/phase1_scraping/run_scraping_specified.py

    # Batch job
    qsub -g YOUR_GROUP scripts/abci_jobs/job_scraping_specified.sh

Output:
    ./data/pdf_downloads/specified_pdfs/
    ./data/pdf_downloads/specified_pdfs/{agency}/{scraper_name}/
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Add 1_scraping directory to path for local imports
SCRAPING_DIR = Path(__file__).parent
PROJECT_ROOT = SCRAPING_DIR.parent
sys.path.insert(0, str(SCRAPING_DIR))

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


def get_abci_config():
    """Get ABCI-specific configuration from environment variables.

    Uses SGE_LOCALDIR for scratch and SGE_O_WORKDIR for persistent storage,
    falling back to /tmp and PROJECT_ROOT respectively.
    """
    scratch_dir = os.environ.get('SGE_LOCALDIR', '/tmp')
    group_dir = os.environ.get('SGE_O_WORKDIR', str(PROJECT_ROOT))

    return {
        'scratch_dir': Path(scratch_dir),
        'group_dir': Path(group_dir),
        'output_dir': Path(group_dir) / 'data' / 'pdf_downloads' / 'specified_pdfs',
        'temp_dir': Path(scratch_dir) / 'pdf_temp',
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1 Scraping: Download specified PDFs for Phase 2"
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
        help="Output directory (default: ./data/pdf_downloads/specified_pdfs)"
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
        default=50,
        help="Maximum concurrent downloads (default: 50)"
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Maximum crawl depth (default: 10)"
    )
    parser.add_argument(
        "--list-only",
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
        "--abci-mode",
        action="store_true",
        help="Use ABCI-specific paths and settings"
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
    scrapers: dict,
    agency: str,
    max_concurrent: int = 50,
    max_depth: int = 10,
) -> dict:
    """Collect PDF URLs from specified seed URLs with deep crawling."""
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

            all_pdfs = set()
            visited_pages = set()
            current_level = set(config.seed_urls)

            semaphore = asyncio.Semaphore(max_concurrent)

            async def fetch_with_sem(url: str) -> tuple:
                async with semaphore:
                    await asyncio.sleep(0.05)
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

                next_level = set()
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

    # Get ABCI config if in ABCI mode
    if args.abci_mode:
        abci_config = get_abci_config()
        output_dir = abci_config['output_dir']
    else:
        output_dir = args.output_dir or (SCRAPING_DIR / 'data' / 'pdf_downloads' / 'specified_pdfs')

    print("=" * 70)
    print(" Phase 1 Scraping: Download SPECIFIED PDFs for Phase 2")
    print(" (URLs defined in CAO/FSA/MOF scraper configurations)")
    print("=" * 70)
    print(f" Site:            {args.site}")
    print(f" Output:          {output_dir}")
    print(f" Max concurrent:  {args.max_concurrent}")
    print(f" Max depth:       {args.max_depth}")
    if args.abci_mode:
        print(" Mode:            ABCI")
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

    # Step 1: Collect URLs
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
    save_urls_path = args.save_urls or (output_dir / 'url_manifest.json')
    print(f"\nSaving URLs to {save_urls_path}")
    save_urls_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_urls_path, 'w', encoding='utf-8') as f:
        json.dump({
            "task": "phase1_specified",
            "purpose": "Phase 2 domain-specific QA fine-tuning",
            "total_pdfs": total_pdfs,
            "timestamp": datetime.now().isoformat(),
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

    output_dir.mkdir(parents=True, exist_ok=True)

    config = DownloadConfig(
        output_dir=output_dir,
        max_concurrent_downloads=args.max_concurrent,
    )

    for site_config in config.sites.values():
        site_config.requests_per_second = 20.0

    start_time = datetime.now()

    # Group URLs by save_dir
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
            full_path = output_dir / save_subdir
            full_path.mkdir(parents=True, exist_ok=True)

            print(f"\n  Downloading to {save_subdir}/ ({len(urls)} files)...")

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
    print(" PHASE 1 SCRAPING SUMMARY - SPECIFIED PDFs (For Phase 2)")
    print("=" * 70)
    print(f" Total URLs:      {len(all_pdf_urls):,}")
    print(f" Downloaded:      {total_success:,}")
    print(f" Skipped:         {total_skipped:,} (already existed)")
    print(f" Failed:          {total_failed:,}")
    print(f" Duration:        {duration:.1f} seconds")
    print(f" Output dir:      {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        print("Using uvloop for improved performance")
    except ImportError:
        pass

    asyncio.run(main())
