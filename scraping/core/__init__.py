"""
Core module for high-performance PDF downloading.

This module provides async-based infrastructure for downloading
hundreds of thousands of PDF files with rate limiting and retry support.
"""

from .config import DownloadConfig, SiteConfig
from .downloader import PDFDownloader
from .rate_limiter import RateLimiterManager
from .progress import ProgressTracker
from .state import DownloadState
from .all_urls import (
    ALL_SCRAPERS,
    CAO_SCRAPERS,
    FSA_SCRAPERS,
    MOF_SCRAPERS,
    ScraperConfig,
    get_all_seed_urls,
)

__all__ = [
    "DownloadConfig",
    "SiteConfig",
    "PDFDownloader",
    "RateLimiterManager",
    "ProgressTracker",
    "DownloadState",
    "ALL_SCRAPERS",
    "CAO_SCRAPERS",
    "FSA_SCRAPERS",
    "MOF_SCRAPERS",
    "ScraperConfig",
    "get_all_seed_urls",
]
