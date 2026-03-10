"""
Duplicate detection module for PDF scraping.

Provides shared functionality to detect and skip PDFs that have already been
downloaded by other scrapers (e.g., run_all_scrapers.py vs run_task2_other.py).

Supports two detection modes:
- File name comparison: Check if filename exists in target directories
- URL list comparison: Check if URL is in a shared list of already-retrieved URLs
"""

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse, unquote

logger = logging.getLogger(__name__)


def extract_filename_from_url(url: str) -> str:
    """Extract filename from URL, handling URL-encoded characters."""
    parsed = urlparse(url)
    path = unquote(parsed.path)
    filename = os.path.basename(path)

    if not filename or not filename.lower().endswith('.pdf'):
        import hashlib
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        filename = f"document_{url_hash}.pdf"

    # Sanitize filename (same logic as downloader.py)
    filename = re.sub(r'[\\/*?:"<>|]', "_", filename)
    return filename


class DuplicateDetector:
    """
    Detects duplicate PDFs across multiple scraper runs.

    Usage:
        detector = DuplicateDetector()
        detector.add_directory("./pdf_downloads/specified_pdfs")
        detector.add_urls_from_file("task1_urls.json")

        # Check before downloading
        if detector.is_duplicate(url):
            print(f"Skipping duplicate: {url}")
    """

    def __init__(self, log_skipped: bool = True):
        """
        Initialize duplicate detector.

        Args:
            log_skipped: If True, log all skipped files
        """
        self._known_filenames: Set[str] = set()
        self._known_urls: Set[str] = set()
        self._scanned_directories: List[Path] = []
        self._log_skipped = log_skipped
        self._skip_log: List[Dict[str, str]] = []

    def add_directory(self, directory: Path, recursive: bool = True) -> int:
        """
        Scan a directory for existing PDFs and add their filenames.

        Args:
            directory: Directory to scan
            recursive: If True, scan subdirectories recursively

        Returns:
            Number of PDF files found
        """
        directory = Path(directory)
        if not directory.exists():
            logger.warning(f"Directory does not exist: {directory}")
            return 0

        count = 0
        if recursive:
            pdf_files = directory.rglob("*.pdf")
        else:
            pdf_files = directory.glob("*.pdf")

        for pdf_file in pdf_files:
            self._known_filenames.add(pdf_file.name.lower())
            count += 1

        self._scanned_directories.append(directory)
        logger.info(f"Scanned {directory}: found {count} existing PDFs")
        return count

    def add_urls(self, urls: List[str]) -> int:
        """
        Add URLs to the known URL set.

        Args:
            urls: List of URLs to add

        Returns:
            Number of URLs added
        """
        initial_count = len(self._known_urls)
        self._known_urls.update(urls)
        added = len(self._known_urls) - initial_count
        logger.info(f"Added {added} URLs to known URL set (total: {len(self._known_urls)})")
        return added

    def add_urls_from_file(self, filepath: Path) -> int:
        """
        Load URLs from a JSON file.

        Supports formats:
        - {"all_urls": ["url1", "url2", ...]}
        - {"all_urls": [{"url": "url1"}, {"url": "url2"}, ...]}
        - {"by_agency": {"CAO": ["url1", ...], "FSA": ["url2", ...]}}
        - ["url1", "url2", ...]

        Args:
            filepath: Path to JSON file

        Returns:
            Number of URLs loaded
        """
        filepath = Path(filepath)
        if not filepath.exists():
            logger.warning(f"URL file does not exist: {filepath}")
            return 0

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.error(f"Failed to load URL file {filepath}: {e}")
            return 0

        urls = []

        # Handle different formats
        if isinstance(data, list):
            urls = data
        elif isinstance(data, dict):
            if "all_urls" in data:
                for item in data["all_urls"]:
                    if isinstance(item, dict):
                        urls.append(item.get("url", ""))
                    else:
                        urls.append(item)
            if "by_agency" in data:
                for agency_urls in data["by_agency"].values():
                    urls.extend(agency_urls)

        # Filter empty strings and add
        urls = [u for u in urls if u]
        return self.add_urls(urls)

    def is_duplicate_by_filename(self, url: str) -> Tuple[bool, Optional[str]]:
        """
        Check if a PDF with the same filename already exists.

        Args:
            url: URL to check

        Returns:
            Tuple of (is_duplicate, reason)
        """
        filename = extract_filename_from_url(url)
        if filename.lower() in self._known_filenames:
            return True, f"filename '{filename}' already exists"
        return False, None

    def is_duplicate_by_url(self, url: str) -> Tuple[bool, Optional[str]]:
        """
        Check if URL is in the known URL set.

        Args:
            url: URL to check

        Returns:
            Tuple of (is_duplicate, reason)
        """
        # Normalize URL (remove trailing slashes, fragments)
        parsed = urlparse(url)
        normalized = parsed._replace(fragment='').geturl().rstrip('/')

        if normalized in self._known_urls or url in self._known_urls:
            return True, "URL already in known URL set"
        return False, None

    def is_duplicate(self, url: str, check_filename: bool = True,
                     check_url: bool = True) -> Tuple[bool, Optional[str]]:
        """
        Check if URL is a duplicate by any method.

        Args:
            url: URL to check
            check_filename: Whether to check by filename
            check_url: Whether to check by URL

        Returns:
            Tuple of (is_duplicate, reason)
        """
        if check_url:
            is_dup, reason = self.is_duplicate_by_url(url)
            if is_dup:
                self._log_skip(url, reason)
                return True, reason

        if check_filename:
            is_dup, reason = self.is_duplicate_by_filename(url)
            if is_dup:
                self._log_skip(url, reason)
                return True, reason

        return False, None

    def filter_duplicates(self, urls: List[str], check_filename: bool = True,
                          check_url: bool = True) -> Tuple[List[str], List[Dict]]:
        """
        Filter out duplicate URLs from a list.

        Args:
            urls: List of URLs to filter
            check_filename: Whether to check by filename
            check_url: Whether to check by URL

        Returns:
            Tuple of (new_urls, skipped_info)
        """
        new_urls = []
        skipped = []

        for url in urls:
            is_dup, reason = self.is_duplicate(url, check_filename, check_url)
            if is_dup:
                skipped.append({"url": url, "reason": reason})
            else:
                new_urls.append(url)

        return new_urls, skipped

    def _log_skip(self, url: str, reason: str):
        """Log a skipped URL."""
        if self._log_skipped:
            self._skip_log.append({
                "url": url,
                "reason": reason,
                "timestamp": datetime.now().isoformat()
            })
            logger.debug(f"Skipped: {url} - {reason}")

    def get_skip_log(self) -> List[Dict]:
        """Get the log of all skipped URLs."""
        return self._skip_log.copy()

    def save_skip_log(self, filepath: Path):
        """Save skip log to a JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "scanned_directories": [str(d) for d in self._scanned_directories],
                "known_filenames_count": len(self._known_filenames),
                "known_urls_count": len(self._known_urls),
                "skipped_count": len(self._skip_log),
                "skipped": self._skip_log
            }, f, indent=2, ensure_ascii=False)
        logger.info(f"Skip log saved to {filepath}")

    def get_stats(self) -> Dict:
        """Get statistics about the detector state."""
        return {
            "known_filenames": len(self._known_filenames),
            "known_urls": len(self._known_urls),
            "scanned_directories": len(self._scanned_directories),
            "skipped_count": len(self._skip_log)
        }

    def print_stats(self):
        """Print statistics to console."""
        stats = self.get_stats()
        print(f"Duplicate Detector Statistics:")
        print(f"  Known filenames:     {stats['known_filenames']:,}")
        print(f"  Known URLs:          {stats['known_urls']:,}")
        print(f"  Scanned directories: {stats['scanned_directories']}")
        print(f"  Skipped so far:      {stats['skipped_count']:,}")


def create_detector_for_task2(
    exclude_dirs: Optional[List[Path]] = None,
    exclude_files: Optional[List[Path]] = None,
    output_dir: Optional[Path] = None,
) -> DuplicateDetector:
    """
    Create a DuplicateDetector configured for run_task2_other.py.

    This automatically scans:
    - Default specified_pdfs directory
    - Individual scraper output directories (MOF/, FSA/, CAO/ subdirs)
    - Custom exclude directories

    Args:
        exclude_dirs: Additional directories to scan
        exclude_files: JSON files with URLs to exclude
        output_dir: Output directory to check for already-downloaded files

    Returns:
        Configured DuplicateDetector
    """
    detector = DuplicateDetector(log_skipped=True)

    # Default directories to scan
    default_exclude_dirs = [
        Path("./pdf_downloads/specified_pdfs"),
        Path("./scraping/MOF"),
        Path("./scraping/FSA"),
        Path("./scraping/CAO"),
    ]

    # Also scan common output directories from individual scrapers
    scraper_output_dirs = [
        # MOF scrapers
        Path("./mof_tax_reform"),
        Path("./mof_filp"),
        Path("./mof_debt_management_reports"),
        Path("./mof_yosan"),
        # FSA scrapers
        Path("./fsa_gijiroku"),
        Path("./fsa_tosin"),
        Path("./fsa_lawguide"),
        Path("./fsa_reports"),
        Path("./fsa_kyousou"),
        Path("./fsa_news"),
        Path("./fsa_sesc"),
        # CAO scrapers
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

    # Scan all directories
    all_dirs = default_exclude_dirs + scraper_output_dirs
    if exclude_dirs:
        all_dirs.extend(exclude_dirs)
    if output_dir:
        all_dirs.append(output_dir)

    total_found = 0
    for directory in all_dirs:
        count = detector.add_directory(directory)
        total_found += count

    # Load URLs from exclude files
    if exclude_files:
        for filepath in exclude_files:
            detector.add_urls_from_file(filepath)

    print(f"Duplicate detector initialized: {total_found:,} existing PDFs found")
    return detector
