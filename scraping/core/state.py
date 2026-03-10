"""
Download state persistence for resume capability.

Allows resuming interrupted downloads without re-downloading existing files.
"""

import json
import asyncio
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Set


@dataclass
class DownloadState:
    """Persistent state for download progress."""

    # URLs that have been successfully downloaded
    completed_urls: Set[str] = field(default_factory=set)

    # URLs that failed after all retries
    failed_urls: Set[str] = field(default_factory=set)

    # URLs currently in the queue (not yet processed)
    pending_urls: Set[str] = field(default_factory=set)

    # Metadata
    started_at: Optional[str] = None
    last_updated: Optional[str] = None
    total_bytes_downloaded: int = 0

    def add_completed(self, url: str, bytes_size: int = 0):
        """Mark URL as completed."""
        self.completed_urls.add(url)
        self.pending_urls.discard(url)
        self.failed_urls.discard(url)
        self.total_bytes_downloaded += bytes_size
        self.last_updated = datetime.now().isoformat()

    def add_failed(self, url: str):
        """Mark URL as failed."""
        self.failed_urls.add(url)
        self.pending_urls.discard(url)
        self.last_updated = datetime.now().isoformat()

    def is_completed(self, url: str) -> bool:
        """Check if URL is already completed."""
        return url in self.completed_urls

    def is_failed(self, url: str) -> bool:
        """Check if URL has permanently failed."""
        return url in self.failed_urls

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "completed_urls": list(self.completed_urls),
            "failed_urls": list(self.failed_urls),
            "pending_urls": list(self.pending_urls),
            "started_at": self.started_at,
            "last_updated": self.last_updated,
            "total_bytes_downloaded": self.total_bytes_downloaded,
            "stats": {
                "completed_count": len(self.completed_urls),
                "failed_count": len(self.failed_urls),
                "pending_count": len(self.pending_urls),
            }
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DownloadState":
        """Create from dictionary."""
        return cls(
            completed_urls=set(data.get("completed_urls", [])),
            failed_urls=set(data.get("failed_urls", [])),
            pending_urls=set(data.get("pending_urls", [])),
            started_at=data.get("started_at"),
            last_updated=data.get("last_updated"),
            total_bytes_downloaded=data.get("total_bytes_downloaded", 0),
        )


class StateManager:
    """Manages persistent download state."""

    def __init__(self, state_file: Path):
        self.state_file = Path(state_file)
        self.state = DownloadState()
        self._lock = asyncio.Lock()
        self._save_interval = 100  # Save every N updates
        self._updates_since_save = 0

    async def load(self) -> bool:
        """Load state from file. Returns True if state was loaded."""
        if not self.state_file.exists():
            self.state.started_at = datetime.now().isoformat()
            return False

        try:
            async with self._lock:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.state = DownloadState.from_dict(data)
            print(f"Loaded state: {len(self.state.completed_urls):,} completed, "
                  f"{len(self.state.failed_urls):,} failed")
            return True
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Could not load state file: {e}")
            self.state = DownloadState()
            self.state.started_at = datetime.now().isoformat()
            return False

    async def save(self, force: bool = False):
        """Save state to file."""
        async with self._lock:
            self._updates_since_save += 1
            if not force and self._updates_since_save < self._save_interval:
                return

            self._updates_since_save = 0
            self.state.last_updated = datetime.now().isoformat()

            self.state_file.parent.mkdir(parents=True, exist_ok=True)

            # Write to temp file then rename for atomicity
            temp_file = self.state_file.with_suffix('.tmp')
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(self.state.to_dict(), f, indent=2, ensure_ascii=False)

            temp_file.replace(self.state_file)

    async def mark_completed(self, url: str, bytes_size: int = 0):
        """Mark URL as completed and periodically save."""
        self.state.add_completed(url, bytes_size)
        await self.save()

    async def mark_failed(self, url: str):
        """Mark URL as failed and periodically save."""
        self.state.add_failed(url)
        await self.save()

    def is_completed(self, url: str) -> bool:
        """Check if URL is completed (thread-safe read)."""
        return self.state.is_completed(url)

    def filter_pending(self, urls: list[str]) -> list[str]:
        """Filter out already completed URLs."""
        return [
            url for url in urls
            if not self.state.is_completed(url)
        ]

    async def set_pending(self, urls: list[str]):
        """Set the pending URL queue."""
        async with self._lock:
            self.state.pending_urls = set(urls)
        await self.save(force=True)

    async def finalize(self):
        """Save final state."""
        await self.save(force=True)
        print(f"State saved to {self.state_file}")
