"""
Configuration classes for the high-performance PDF downloader.

Optimized for dual Intel Xeon Platinum 8558 (96 cores, 192 threads).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class SiteConfig:
    """Configuration for a specific government site."""

    name: str
    domain: str
    requests_per_second: float = 30.0
    max_connections_per_host: int = 50

    # Adaptive rate limiting
    min_rate: float = 5.0       # Minimum rate when throttled
    rate_recovery_time: float = 60.0  # Seconds to wait before increasing rate


@dataclass
class DownloadConfig:
    """Global configuration for the PDF downloader."""

    # Concurrency settings (optimized for 192 threads)
    max_concurrent_downloads: int = 192
    max_total_connections: int = 200

    # Network settings
    timeout_connect: float = 30.0
    timeout_total: float = 300.0  # 5 minutes for large PDFs
    chunk_size: int = 65536       # 64KB chunks for NVMe

    # Retry settings
    retry_attempts: int = 5
    retry_start_timeout: float = 1.0
    retry_max_timeout: float = 60.0
    retry_statuses: tuple = (429, 500, 502, 503, 504)

    # Rate limiting (polite crawling)
    random_delay_min: float = 0.05   # 50ms
    random_delay_max: float = 0.15   # 150ms

    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("./pdf_downloads"))
    state_file: Path = field(default_factory=lambda: Path("./.download_state.json"))

    # User agent
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

    # Site configurations
    sites: dict = field(default_factory=lambda: {
        "cao.go.jp": SiteConfig(
            name="Cabinet Office (CAO)",
            domain="cao.go.jp",
            requests_per_second=30.0,
        ),
        "fsa.go.jp": SiteConfig(
            name="Financial Services Agency (FSA)",
            domain="fsa.go.jp",
            requests_per_second=30.0,
        ),
        "mof.go.jp": SiteConfig(
            name="Ministry of Finance (MOF)",
            domain="mof.go.jp",
            requests_per_second=30.0,
        ),
        "bb.mof.go.jp": SiteConfig(
            name="MOF Budget Bureau",
            domain="bb.mof.go.jp",
            requests_per_second=30.0,
        ),
        "esri.cao.go.jp": SiteConfig(
            name="ESRI (Economic and Social Research Institute)",
            domain="esri.cao.go.jp",
            requests_per_second=30.0,
        ),
    })

    def get_site_config(self, domain: str) -> SiteConfig:
        """Get site config for a domain, with fallback to default."""
        for key, config in self.sites.items():
            if key in domain:
                return config
        # Default config for unknown domains
        return SiteConfig(
            name="Unknown",
            domain=domain,
            requests_per_second=10.0,  # Conservative for unknown sites
        )


# Default configuration instance
DEFAULT_CONFIG = DownloadConfig()
