"""
Per-site rate limiter using leaky bucket algorithm.

Provides polite crawling with adaptive rate reduction on throttling.
"""

import asyncio
import time
from typing import Optional
from urllib.parse import urlparse

try:
    from aiolimiter import AsyncLimiter
except ImportError:
    # Fallback implementation if aiolimiter not installed
    class AsyncLimiter:
        """Simple semaphore-based fallback rate limiter."""

        def __init__(self, max_rate: float, time_period: float = 1.0):
            self._rate = max_rate
            self._period = time_period
            self._semaphore = asyncio.Semaphore(int(max_rate))
            self._last_reset = time.monotonic()

        async def acquire(self, amount: float = 1):
            await self._semaphore.acquire()
            # Release after time period
            asyncio.get_event_loop().call_later(
                self._period / self._rate,
                self._semaphore.release
            )

        async def __aenter__(self):
            await self.acquire()
            return self

        async def __aexit__(self, *args):
            pass


from .config import DownloadConfig, SiteConfig


class AdaptiveRateLimiter:
    """Rate limiter with adaptive slowdown on throttling."""

    def __init__(self, site_config: SiteConfig):
        self.config = site_config
        self.current_rate = site_config.requests_per_second
        self._limiter = AsyncLimiter(self.current_rate, 1.0)
        self._throttle_count = 0
        self._last_throttle = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        """Acquire rate limit token."""
        await self._limiter.acquire()

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, *args):
        pass

    async def report_throttle(self):
        """Report a throttling event (429/503), reduce rate."""
        async with self._lock:
            self._throttle_count += 1
            self._last_throttle = time.monotonic()

            # Reduce rate by half, but not below minimum
            new_rate = max(
                self.config.min_rate,
                self.current_rate / 2
            )

            if new_rate != self.current_rate:
                self.current_rate = new_rate
                self._limiter = AsyncLimiter(self.current_rate, 1.0)
                print(f"[{self.config.name}] Rate reduced to {self.current_rate:.1f}/sec")

    async def try_recover_rate(self):
        """Try to increase rate if no recent throttling."""
        async with self._lock:
            now = time.monotonic()
            time_since_throttle = now - self._last_throttle

            if time_since_throttle > self.config.rate_recovery_time:
                target_rate = self.config.requests_per_second
                if self.current_rate < target_rate:
                    # Slowly increase rate
                    new_rate = min(target_rate, self.current_rate * 1.5)
                    self.current_rate = new_rate
                    self._limiter = AsyncLimiter(self.current_rate, 1.0)
                    print(f"[{self.config.name}] Rate increased to {self.current_rate:.1f}/sec")


class RateLimiterManager:
    """Manages rate limiters for multiple sites."""

    def __init__(self, config: DownloadConfig):
        self.config = config
        self._limiters: dict[str, AdaptiveRateLimiter] = {}
        self._lock = asyncio.Lock()

    def _get_domain_key(self, url: str) -> str:
        """Extract domain key from URL."""
        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        # Find matching site config
        for key in self.config.sites.keys():
            if key in domain:
                return key

        return domain

    async def get_limiter(self, url: str) -> AdaptiveRateLimiter:
        """Get or create rate limiter for URL's domain."""
        key = self._get_domain_key(url)

        async with self._lock:
            if key not in self._limiters:
                site_config = self.config.get_site_config(key)
                self._limiters[key] = AdaptiveRateLimiter(site_config)

            return self._limiters[key]

    async def acquire_for_url(self, url: str):
        """Acquire rate limit for a URL."""
        limiter = await self.get_limiter(url)
        await limiter.acquire()

    async def report_throttle(self, url: str):
        """Report throttling for a URL's domain."""
        limiter = await self.get_limiter(url)
        await limiter.report_throttle()

    def get_stats(self) -> dict:
        """Get current rate limiter statistics."""
        return {
            key: {
                "current_rate": limiter.current_rate,
                "throttle_count": limiter._throttle_count,
            }
            for key, limiter in self._limiters.items()
        }
