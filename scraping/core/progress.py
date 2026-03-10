"""
Progress tracking with tqdm integration.

Provides real-time progress updates for large-scale downloads.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

try:
    from tqdm import tqdm
    from tqdm.asyncio import tqdm_asyncio
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


@dataclass
class DownloadMetrics:
    """Metrics for download progress."""

    total_urls: int = 0
    completed: int = 0
    failed: int = 0
    skipped: int = 0  # Already downloaded
    bytes_downloaded: int = 0
    started_at: float = field(default_factory=time.time)

    @property
    def success_rate(self) -> float:
        """Calculate success rate as percentage."""
        attempted = self.completed + self.failed
        if attempted == 0:
            return 100.0
        return (self.completed / attempted) * 100

    @property
    def elapsed_seconds(self) -> float:
        """Calculate elapsed time."""
        return time.time() - self.started_at

    @property
    def throughput_files_per_sec(self) -> float:
        """Calculate files downloaded per second."""
        elapsed = self.elapsed_seconds
        if elapsed == 0:
            return 0.0
        return (self.completed + self.skipped) / elapsed

    @property
    def throughput_mbps(self) -> float:
        """Calculate throughput in MB/s."""
        elapsed = self.elapsed_seconds
        if elapsed == 0:
            return 0.0
        return (self.bytes_downloaded / 1_000_000) / elapsed

    @property
    def eta_seconds(self) -> Optional[float]:
        """Estimate time remaining."""
        processed = self.completed + self.failed + self.skipped
        remaining = self.total_urls - processed
        if remaining <= 0:
            return 0.0
        rate = self.throughput_files_per_sec
        if rate <= 0:
            return None
        return remaining / rate


class ProgressTracker:
    """Thread-safe progress tracker with tqdm."""

    def __init__(self, total: int, desc: str = "Downloading PDFs"):
        self.metrics = DownloadMetrics(total_urls=total)
        self._lock = asyncio.Lock()
        self._pbar: Optional[tqdm] = None
        self._desc = desc

        if TQDM_AVAILABLE:
            self._pbar = tqdm(
                total=total,
                desc=desc,
                unit="files",
                unit_scale=True,
                dynamic_ncols=True,
            )

    async def update_success(self, bytes_size: int = 0):
        """Record a successful download."""
        async with self._lock:
            self.metrics.completed += 1
            self.metrics.bytes_downloaded += bytes_size
            if self._pbar:
                self._pbar.update(1)
                self._update_postfix()

    async def update_failed(self):
        """Record a failed download."""
        async with self._lock:
            self.metrics.failed += 1
            if self._pbar:
                self._pbar.update(1)
                self._update_postfix()

    async def update_skipped(self):
        """Record a skipped download (already exists)."""
        async with self._lock:
            self.metrics.skipped += 1
            if self._pbar:
                self._pbar.update(1)
                self._update_postfix()

    def _update_postfix(self):
        """Update progress bar postfix with stats."""
        if self._pbar:
            self._pbar.set_postfix({
                "ok": self.metrics.completed,
                "fail": self.metrics.failed,
                "skip": self.metrics.skipped,
                "MB/s": f"{self.metrics.throughput_mbps:.1f}",
            })

    def close(self):
        """Close the progress bar."""
        if self._pbar:
            self._pbar.close()

    def print_summary(self):
        """Print final summary."""
        m = self.metrics
        print("\n" + "=" * 60)
        print("DOWNLOAD SUMMARY")
        print("=" * 60)
        print(f"Total URLs:      {m.total_urls:,}")
        print(f"Completed:       {m.completed:,}")
        print(f"Failed:          {m.failed:,}")
        print(f"Skipped:         {m.skipped:,}")
        print(f"Success rate:    {m.success_rate:.1f}%")
        print(f"Data downloaded: {m.bytes_downloaded / 1_000_000:.1f} MB")
        print(f"Elapsed time:    {m.elapsed_seconds:.1f} seconds")
        print(f"Throughput:      {m.throughput_files_per_sec:.1f} files/sec")
        print(f"Bandwidth:       {m.throughput_mbps:.1f} MB/s")
        print("=" * 60)


class SimpleProgress:
    """Simple progress tracker without tqdm."""

    def __init__(self, total: int, desc: str = "Downloading"):
        self.total = total
        self.desc = desc
        self.completed = 0
        self.failed = 0
        self._last_print = 0

    async def update_success(self, bytes_size: int = 0):
        self.completed += 1
        await self._maybe_print()

    async def update_failed(self):
        self.failed += 1
        await self._maybe_print()

    async def update_skipped(self):
        self.completed += 1
        await self._maybe_print()

    async def _maybe_print(self):
        """Print progress every 100 items."""
        processed = self.completed + self.failed
        if processed - self._last_print >= 100 or processed == self.total:
            percent = (processed / self.total) * 100
            print(f"[{self.desc}] {processed}/{self.total} ({percent:.1f}%)")
            self._last_print = processed

    def close(self):
        pass

    def print_summary(self):
        print(f"\nCompleted: {self.completed}, Failed: {self.failed}")


def create_progress_tracker(total: int, desc: str = "Downloading PDFs") -> ProgressTracker:
    """Create appropriate progress tracker based on available libraries."""
    if TQDM_AVAILABLE:
        return ProgressTracker(total, desc)
    else:
        return SimpleProgress(total, desc)
