"""
Async URL collector for discovering PDF URLs from government sites.

Integrates with existing scraper patterns and provides efficient URL discovery.
"""

import asyncio
import re
from typing import Optional, Set, List, Tuple
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass, field

try:
    import aiohttp
    from aiohttp import ClientTimeout, TCPConnector
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

try:
    import aiometer
    AIOMETER_AVAILABLE = True
except ImportError:
    AIOMETER_AVAILABLE = False

from .config import DownloadConfig
from .rate_limiter import RateLimiterManager


@dataclass
class URLCollectionResult:
    """Result of URL collection from a page."""

    source_url: str
    pdf_urls: Set[str] = field(default_factory=set)
    html_links: Set[str] = field(default_factory=set)
    error: Optional[str] = None


class AsyncURLCollector:
    """Async collector for PDF URLs from HTML pages."""

    def __init__(self, config: Optional[DownloadConfig] = None):
        self.config = config or DownloadConfig()
        self.rate_limiter = RateLimiterManager(self.config)
        self._session: Optional[aiohttp.ClientSession] = None
        self._connector: Optional[TCPConnector] = None

    async def __aenter__(self):
        await self._create_session()
        return self

    async def __aexit__(self, *args):
        await self._close_session()

    async def _create_session(self):
        """Create aiohttp session."""
        if not AIOHTTP_AVAILABLE:
            raise ImportError("aiohttp required")

        self._connector = TCPConnector(
            limit=100,
            limit_per_host=30,
            ttl_dns_cache=300,
        )

        timeout = ClientTimeout(connect=30, total=60)

        headers = {
            "User-Agent": self.config.user_agent,
            "Accept": "text/html,application/xhtml+xml,*/*",
        }

        self._session = aiohttp.ClientSession(
            connector=self._connector,
            timeout=timeout,
            headers=headers,
        )

    async def _close_session(self):
        if self._session:
            await self._session.close()
        if self._connector:
            await self._connector.close()

    async def collect_from_page(
        self,
        page_url: str,
        domain_filter: Optional[str] = None,
        follow_links: bool = False,
    ) -> URLCollectionResult:
        """
        Collect PDF URLs from a single HTML page.

        Args:
            page_url: URL of the page to scan
            domain_filter: Only include URLs containing this domain
            follow_links: Whether to extract HTML links for further crawling
        """
        if not BS4_AVAILABLE:
            raise ImportError("beautifulsoup4 required")

        result = URLCollectionResult(source_url=page_url)

        try:
            await self.rate_limiter.acquire_for_url(page_url)

            async with self._session.get(page_url) as response:
                if response.status == 404:
                    result.error = "404 Not Found"
                    return result

                response.raise_for_status()

                # Detect encoding
                content_type = response.headers.get('Content-Type', '')
                if 'shift_jis' in content_type.lower() or 'sjis' in content_type.lower():
                    encoding = 'shift_jis'
                else:
                    encoding = response.charset or 'utf-8'

                try:
                    text = await response.text(encoding=encoding)
                except UnicodeDecodeError:
                    # Fallback to utf-8 with error handling
                    raw = await response.read()
                    text = raw.decode('utf-8', errors='replace')

            soup = BeautifulSoup(text, 'html.parser')
            parsed_base = urlparse(page_url)

            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                abs_url = urljoin(page_url, href)
                parsed = urlparse(abs_url)

                # Remove fragment
                abs_url = parsed._replace(fragment='').geturl()

                # Apply domain filter
                if domain_filter and domain_filter not in parsed.netloc:
                    continue

                # Skip non-http schemes
                if not parsed.scheme.startswith('http'):
                    continue

                # Classify URL
                path_lower = parsed.path.lower()
                if path_lower.endswith('.pdf'):
                    result.pdf_urls.add(abs_url)
                elif follow_links and path_lower.endswith(('.html', '.htm')):
                    result.html_links.add(abs_url)

            return result

        except asyncio.TimeoutError:
            result.error = "Timeout"
        except aiohttp.ClientError as e:
            result.error = f"Client error: {str(e)}"
        except Exception as e:
            result.error = f"Error: {str(e)}"

        return result

    async def collect_from_pages(
        self,
        page_urls: List[str],
        domain_filter: Optional[str] = None,
        follow_links: bool = True,
        max_depth: int = 2,
        max_concurrent: int = 50,
    ) -> Tuple[Set[str], Set[str]]:
        """
        Collect PDF URLs from multiple pages with optional crawling.

        Args:
            page_urls: Starting URLs to scan
            domain_filter: Only include URLs containing this domain
            follow_links: Whether to follow HTML links
            max_depth: Maximum crawl depth
            max_concurrent: Max concurrent requests

        Returns:
            Tuple of (pdf_urls, visited_pages)
        """
        all_pdf_urls: Set[str] = set()
        visited_pages: Set[str] = set()
        current_level: Set[str] = set(page_urls)

        for depth in range(max_depth):
            # Filter already visited
            to_visit = current_level - visited_pages
            if not to_visit:
                break

            print(f"  Level {depth + 1}: Scanning {len(to_visit)} pages...")

            next_level: Set[str] = set()

            if AIOMETER_AVAILABLE:
                async with aiometer.amap(
                    lambda url: self.collect_from_page(url, domain_filter, follow_links),
                    list(to_visit),
                    max_at_once=max_concurrent,
                ) as results:
                    async for result in results:
                        visited_pages.add(result.source_url)
                        all_pdf_urls.update(result.pdf_urls)
                        if follow_links:
                            next_level.update(result.html_links)
            else:
                semaphore = asyncio.Semaphore(max_concurrent)

                async def collect_with_sem(url: str) -> URLCollectionResult:
                    async with semaphore:
                        return await self.collect_from_page(url, domain_filter, follow_links)

                tasks = [collect_with_sem(url) for url in to_visit]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for result in results:
                    if isinstance(result, URLCollectionResult):
                        visited_pages.add(result.source_url)
                        all_pdf_urls.update(result.pdf_urls)
                        if follow_links:
                            next_level.update(result.html_links)

            current_level = next_level
            print(f"    Found {len(all_pdf_urls)} PDF URLs so far")

        return all_pdf_urls, visited_pages


# ============================================================================
# Site-specific URL generators (ported from existing scrapers)
# ============================================================================

def generate_fsa_news_urls() -> List[str]:
    """Generate FSA news index URLs (H12-H30, R1-R6)."""
    urls = ["https://www.fsa.go.jp/news/index.html"]
    for i in range(12, 31):
        urls.append(f"https://www.fsa.go.jp/news/{i}_news_menu.html")
    for i in range(1, 7):
        urls.append(f"https://www.fsa.go.jp/news/r{i}_news_menu.html")
    return urls


def generate_fsa_sesc_urls() -> List[str]:
    """Generate FSA SESC press release URLs (S63-R7)."""
    urls = []
    for i in range(63, 65):  # S63-S64
        urls.append(f"https://www.fsa.go.jp/sesc/news/s{i}/index.html")
    for i in range(1, 32):  # H1-H31
        urls.append(f"https://www.fsa.go.jp/sesc/news/h{i}/index.html")
    for i in range(1, 8):  # R1-R7
        urls.append(f"https://www.fsa.go.jp/sesc/news/r{i}/index.html")
    return urls


def generate_mof_archive_urls() -> List[str]:
    """Generate MOF budget archive URLs (S39-R7)."""
    base = 'https://www.bb.mof.go.jp/archive/'
    urls = []
    for y in range(39, 65):
        urls.append(f"{base}showa{y}.html")
    for y in range(1, 32):
        urls.append(f"{base}heisei{y}.html")
    for y in range(1, 8):
        urls.append(f"{base}reiwa{y}.html")
    return urls


def generate_mof_debt_report_urls() -> List[str]:
    """Generate MOF debt management report URLs (R2-R7)."""
    base = "https://www.mof.go.jp/jgbs/publication/debt_management_report/"
    urls = []
    for y in range(2, 8):
        urls.append(f"{base}{2018 + y}/index.html")
    return urls


def generate_cao_shimon_urls() -> List[str]:
    """Generate CAO economic and fiscal policy council URLs."""
    return [
        "https://www5.cao.go.jp/keizai-shimon/index.html",
    ]


def generate_cao_zeicho_urls() -> List[str]:
    """Generate CAO tax commission URLs."""
    base = "https://www.cao.go.jp/zei-cho/"
    urls = [f"{base}gijiroku/zeicho.html"]
    for y in range(21, 27):  # R3-R8 -> 2021-2026
        urls.append(f"{base}gijiroku/zeicho{y}.html")
    return urls


def generate_cao_esri_urls() -> List[str]:
    """Generate ESRI research paper URLs."""
    return [
        "https://www.esri.cao.go.jp/jp/esri/archive/menu.html",
        "https://www.esri.cao.go.jp/jp/esri/archive/e_dis/e_discus.html",
        "https://www.esri.cao.go.jp/jp/esri/archive/bun/bun_menu.html",
        "https://www.esri.cao.go.jp/jp/esri/archive/e_rnote/e_rnote.html",
    ]


def get_all_seed_urls() -> dict:
    """Get all seed URLs organized by site."""
    return {
        "FSA": {
            "news": generate_fsa_news_urls(),
            "sesc": generate_fsa_sesc_urls(),
        },
        "MOF": {
            "archive": generate_mof_archive_urls(),
            "debt_reports": generate_mof_debt_report_urls(),
        },
        "CAO": {
            "shimon": generate_cao_shimon_urls(),
            "zeicho": generate_cao_zeicho_urls(),
            "esri": generate_cao_esri_urls(),
        },
    }


async def collect_all_pdf_urls(
    config: Optional[DownloadConfig] = None,
    sites: Optional[List[str]] = None,
    max_concurrent: int = 50,
) -> dict:
    """
    Collect all PDF URLs from all configured sites.

    Args:
        config: Download configuration
        sites: List of sites to collect from (FSA, MOF, CAO)
        max_concurrent: Max concurrent requests

    Returns:
        Dict with pdf_urls by category and total count
    """
    all_seeds = get_all_seed_urls()

    if sites:
        all_seeds = {k: v for k, v in all_seeds.items() if k in sites}

    results = {
        "by_category": {},
        "all_urls": set(),
        "stats": {},
    }

    async with AsyncURLCollector(config) as collector:
        for site_name, categories in all_seeds.items():
            print(f"\nCollecting from {site_name}...")

            for category, seed_urls in categories.items():
                print(f"  Category: {category} ({len(seed_urls)} seed URLs)")

                # Determine domain filter
                if site_name == "FSA":
                    domain_filter = "fsa.go.jp"
                elif site_name == "MOF":
                    domain_filter = "mof.go.jp"
                elif site_name == "CAO":
                    domain_filter = "cao.go.jp"
                else:
                    domain_filter = None

                pdf_urls, visited = await collector.collect_from_pages(
                    seed_urls,
                    domain_filter=domain_filter,
                    follow_links=True,
                    max_depth=2,
                    max_concurrent=max_concurrent,
                )

                key = f"{site_name}_{category}"
                results["by_category"][key] = list(pdf_urls)
                results["all_urls"].update(pdf_urls)
                results["stats"][key] = {
                    "seed_urls": len(seed_urls),
                    "pages_visited": len(visited),
                    "pdfs_found": len(pdf_urls),
                }

    results["total_pdfs"] = len(results["all_urls"])
    results["all_urls"] = list(results["all_urls"])

    print(f"\n{'='*60}")
    print(f"URL Collection Complete")
    print(f"{'='*60}")
    for key, stats in results["stats"].items():
        print(f"  {key}: {stats['pdfs_found']:,} PDFs from {stats['pages_visited']} pages")
    print(f"  TOTAL: {results['total_pdfs']:,} unique PDF URLs")
    print(f"{'='*60}")

    return results
