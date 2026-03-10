"""
High-performance async PDF downloader.

Uses aiohttp with connection pooling, retry, and rate limiting.
Optimized for dual Intel Xeon Platinum 8558 (192 threads).
"""

import asyncio
import random
import re
import os
from pathlib import Path
from typing import Optional, Tuple, Callable, AsyncIterator
from urllib.parse import urlparse, unquote
from dataclasses import dataclass

try:
    import aiohttp
    from aiohttp import ClientTimeout, TCPConnector
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False

try:
    from aiohttp_retry import RetryClient, JitterRetry
    RETRY_AVAILABLE = True
except ImportError:
    RETRY_AVAILABLE = False

try:
    import aiofiles
    AIOFILES_AVAILABLE = True
except ImportError:
    AIOFILES_AVAILABLE = False

try:
    import aiometer
    AIOMETER_AVAILABLE = True
except ImportError:
    AIOMETER_AVAILABLE = False

from .config import DownloadConfig
from .rate_limiter import RateLimiterManager
from .progress import ProgressTracker, create_progress_tracker
from .state import StateManager


@dataclass
class DownloadResult:
    """Result of a single download attempt."""

    url: str
    success: bool
    filepath: Optional[Path] = None
    bytes_size: int = 0
    error: Optional[str] = None
    skipped: bool = False  # True if file already existed


def sanitize_filename(url: str, prefix: str = "") -> str:
    """Extract and sanitize filename from URL."""
    parsed = urlparse(url)
    path = unquote(parsed.path)
    filename = os.path.basename(path)

    if not filename or not filename.lower().endswith('.pdf'):
        # Generate filename from URL hash
        import hashlib
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        filename = f"document_{url_hash}.pdf"

    # Sanitize filename
    filename = re.sub(r'[\\/*?:"<>|]', "_", filename)

    # Add prefix if provided
    if prefix:
        filename = f"{prefix}_{filename}"

    return filename


class PDFDownloader:
    """High-performance async PDF downloader."""

    def __init__(self, config: Optional[DownloadConfig] = None):
        self.config = config or DownloadConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        self.rate_limiter = RateLimiterManager(self.config)
        self.state_manager = StateManager(self.config.state_file)

        self._session: Optional[aiohttp.ClientSession] = None
        self._connector: Optional[TCPConnector] = None

    async def __aenter__(self):
        await self._create_session()
        await self.state_manager.load()
        return self

    async def __aexit__(self, *args):
        await self._close_session()
        await self.state_manager.finalize()

    async def _create_session(self):
        """Create aiohttp session with connection pooling."""
        if not AIOHTTP_AVAILABLE:
            raise ImportError("aiohttp is required. Install with: pip install aiohttp")

        self._connector = TCPConnector(
            limit=self.config.max_total_connections,
            limit_per_host=50,
            ttl_dns_cache=300,  # Cache DNS for 5 minutes
            keepalive_timeout=60,
            enable_cleanup_closed=True,
        )

        timeout = ClientTimeout(
            connect=self.config.timeout_connect,
            total=self.config.timeout_total,
        )

        headers = {
            "User-Agent": self.config.user_agent,
            "Accept": "application/pdf,*/*",
            "Accept-Encoding": "gzip, deflate",
        }

        if RETRY_AVAILABLE:
            retry_options = JitterRetry(
                attempts=self.config.retry_attempts,
                start_timeout=self.config.retry_start_timeout,
                max_timeout=self.config.retry_max_timeout,
                statuses=set(self.config.retry_statuses),
            )
            self._session = RetryClient(
                connector=self._connector,
                timeout=timeout,
                headers=headers,
                retry_options=retry_options,
            )
        else:
            self._session = aiohttp.ClientSession(
                connector=self._connector,
                timeout=timeout,
                headers=headers,
            )

    async def _close_session(self):
        """Close the session."""
        if self._session:
            await self._session.close()
        if self._connector:
            await self._connector.close()

    async def _download_one(
        self,
        url: str,
        progress: Optional[ProgressTracker] = None,
        prefix: str = "",
    ) -> DownloadResult:
        """Download a single PDF file."""

        # Check if already downloaded
        if self.state_manager.is_completed(url):
            if progress:
                await progress.update_skipped()
            return DownloadResult(
                url=url,
                success=True,
                skipped=True,
            )

        filename = sanitize_filename(url, prefix)
        filepath = self.config.output_dir / filename

        # Check if file exists on disk
        if filepath.exists() and filepath.stat().st_size > 0:
            # Mark as completed and skip
            await self.state_manager.mark_completed(url, filepath.stat().st_size)
            if progress:
                await progress.update_skipped()
            return DownloadResult(
                url=url,
                success=True,
                filepath=filepath,
                bytes_size=filepath.stat().st_size,
                skipped=True,
            )

        try:
            # Rate limiting
            await self.rate_limiter.acquire_for_url(url)

            # Add random delay for politeness
            delay = random.uniform(
                self.config.random_delay_min,
                self.config.random_delay_max
            )
            await asyncio.sleep(delay)

            # Download
            async with self._session.get(url) as response:
                if response.status == 404:
                    await self.state_manager.mark_failed(url)
                    if progress:
                        await progress.update_failed()
                    return DownloadResult(
                        url=url,
                        success=False,
                        error="404 Not Found",
                    )

                if response.status == 429:
                    await self.rate_limiter.report_throttle(url)

                response.raise_for_status()

                # Stream to disk
                content_length = response.headers.get('Content-Length')
                total_size = int(content_length) if content_length else 0

                if AIOFILES_AVAILABLE:
                    async with aiofiles.open(filepath, 'wb') as f:
                        bytes_written = 0
                        async for chunk in response.content.iter_chunked(
                            self.config.chunk_size
                        ):
                            await f.write(chunk)
                            bytes_written += len(chunk)
                else:
                    # Fallback to sync write in thread pool
                    content = await response.read()
                    bytes_written = len(content)
                    await asyncio.to_thread(self._write_sync, filepath, content)

            await self.state_manager.mark_completed(url, bytes_written)
            if progress:
                await progress.update_success(bytes_written)

            return DownloadResult(
                url=url,
                success=True,
                filepath=filepath,
                bytes_size=bytes_written,
            )

        except asyncio.TimeoutError:
            error = "Timeout"
        except aiohttp.ClientResponseError as e:
            if e.status == 429:
                await self.rate_limiter.report_throttle(url)
            error = f"HTTP {e.status}: {e.message}"
        except aiohttp.ClientError as e:
            error = f"Client error: {str(e)}"
        except Exception as e:
            error = f"Unexpected error: {str(e)}"

        await self.state_manager.mark_failed(url)
        if progress:
            await progress.update_failed()

        return DownloadResult(
            url=url,
            success=False,
            error=error,
        )

    def _write_sync(self, filepath: Path, content: bytes):
        """Synchronous file write (fallback)."""
        with open(filepath, 'wb') as f:
            f.write(content)

    async def download_all(
        self,
        urls: list[str],
        prefix: str = "",
        max_concurrent: Optional[int] = None,
    ) -> list[DownloadResult]:
        """
        Download all PDFs with concurrency control.

        Args:
            urls: List of PDF URLs to download
            prefix: Optional prefix for filenames
            max_concurrent: Override max concurrent downloads

        Returns:
            List of DownloadResult objects
        """
        max_concurrent = max_concurrent or self.config.max_concurrent_downloads

        # Filter out already completed URLs
        pending_urls = self.state_manager.filter_pending(urls)
        skipped_count = len(urls) - len(pending_urls)

        if skipped_count > 0:
            print(f"Skipping {skipped_count:,} already downloaded URLs")

        if not pending_urls:
            print("All URLs already downloaded!")
            return []

        await self.state_manager.set_pending(pending_urls)

        progress = create_progress_tracker(
            total=len(urls),
            desc="Downloading PDFs"
        )

        # Pre-update for skipped
        for _ in range(skipped_count):
            await progress.update_skipped()

        results = []

        if AIOMETER_AVAILABLE:
            # Use aiometer for efficient concurrent scheduling
            async with aiometer.amap(
                lambda url: self._download_one(url, progress, prefix),
                pending_urls,
                max_at_once=max_concurrent,
            ) as outcomes:
                async for result in outcomes:
                    results.append(result)
        else:
            # Fallback to semaphore-based concurrency
            semaphore = asyncio.Semaphore(max_concurrent)

            async def download_with_sem(url: str) -> DownloadResult:
                async with semaphore:
                    return await self._download_one(url, progress, prefix)

            tasks = [download_with_sem(url) for url in pending_urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Handle exceptions
            results = [
                r if isinstance(r, DownloadResult)
                else DownloadResult(url="unknown", success=False, error=str(r))
                for r in results
            ]

        progress.close()
        progress.print_summary()

        # Print rate limiter stats
        stats = self.rate_limiter.get_stats()
        if stats:
            print("\nRate limiter stats:")
            for domain, s in stats.items():
                print(f"  {domain}: {s['current_rate']:.1f}/sec, "
                      f"throttled {s['throttle_count']} times")

        return results


async def download_pdfs(
    urls: list[str],
    output_dir: Path = Path("./pdf_downloads"),
    max_concurrent: int = 192,
    prefix: str = "",
) -> list[DownloadResult]:
    """
    Convenience function to download PDFs.

    Args:
        urls: List of PDF URLs
        output_dir: Output directory
        max_concurrent: Max concurrent downloads
        prefix: Filename prefix

    Returns:
        List of DownloadResult objects
    """
    config = DownloadConfig(
        output_dir=output_dir,
        max_concurrent_downloads=max_concurrent,
    )

    async with PDFDownloader(config) as downloader:
        return await downloader.download_all(urls, prefix=prefix)
