#!/usr/bin/env python3
"""
split_pdfs_for_jobs.py - Split PDFs into non-overlapping job manifests for ABCI

Optimized for tens of millions of PDFs with:
- Parallel page counting (ThreadPoolExecutor)
- Persistent page count cache
- Generator-based streaming discovery (low memory)
- YAML-based source configuration
- Progress tracking (tqdm)
- Checkpoint/resume capability

Usage:
    # Basic usage with source directories
    python scripts/split_pdfs_for_jobs.py \\
        --source_dirs /path/to/folder1 /path/to/folder2 \\
        --output_manifest_dir ./manifests

    # With YAML source configuration
    python scripts/split_pdfs_for_jobs.py \\
        --source_config ./pdf_sources.yaml \\
        --output_manifest_dir ./manifests

    # Resume interrupted run
    python scripts/split_pdfs_for_jobs.py \\
        --source_dirs /path/to/pdfs \\
        --resume

Output:
    manifests/
        ocr_job_01.json ... ocr_job_XX.json
        qa_job_01.json ... qa_job_XX.json
        summary.json
"""

import argparse
import fnmatch
import json
import logging
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, List, Optional, Set, Tuple

# Try to import tqdm for progress bars
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    def tqdm(iterable, *args, **kwargs):
        """Fallback when tqdm is not available."""
        return iterable

# Try to import PyYAML for source configuration
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

# Try to import fitz (PyMuPDF) for page counting
try:
    import fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class PDFSource:
    """Configuration for a PDF source directory."""
    name: str
    path: Path
    priority: int = 1  # Higher priority = more pages allocated
    include_patterns: List[str] = field(default_factory=lambda: ['**/*.pdf', '**/*.PDF'])
    exclude_patterns: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> 'PDFSource':
        """Create from dictionary (YAML/JSON)."""
        return cls(
            name=data.get('name', 'unnamed'),
            path=Path(data['path']),
            priority=data.get('priority', 1),
            include_patterns=data.get('include_patterns', ['**/*.pdf', '**/*.PDF']),
            exclude_patterns=data.get('exclude_patterns', [])
        )


@dataclass
class DiscoveryState:
    """Checkpoint state for PDF discovery and manifest creation."""
    completed_sources: List[str] = field(default_factory=list)
    discovered_pdfs: int = 0
    ocr_pages: int = 0
    qa_pages: int = 0
    ocr_jobs_created: int = 0
    qa_jobs_created: int = 0
    last_update: str = ""

    def save(self, checkpoint_file: Path):
        """Atomic save with temp file."""
        self.last_update = datetime.now().isoformat()
        temp = checkpoint_file.with_suffix('.tmp')
        temp.write_text(json.dumps(asdict(self), indent=2), encoding='utf-8')
        temp.replace(checkpoint_file)
        logger.debug(f"Checkpoint saved: {checkpoint_file}")

    @classmethod
    def load(cls, checkpoint_file: Path) -> 'DiscoveryState':
        """Load existing checkpoint or return empty state."""
        if checkpoint_file.exists():
            try:
                data = json.loads(checkpoint_file.read_text(encoding='utf-8'))
                logger.info(f"Resuming from checkpoint: {data['discovered_pdfs']} PDFs discovered")
                return cls(**data)
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")
        return cls()


# =============================================================================
# Page Count Cache
# =============================================================================

class PageCountCache:
    """
    Persistent cache for PDF page counts.

    Stores page counts with file modification times to detect changes.
    Uses atomic writes to prevent corruption.
    """

    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self._cache: Dict[str, Tuple[int, float]] = {}  # path -> (count, mtime)
        self._dirty = False
        self._load()

    def _load(self):
        """Load cache from disk."""
        if self.cache_file.exists():
            try:
                data = json.loads(self.cache_file.read_text(encoding='utf-8'))
                self._cache = {k: tuple(v) for k, v in data.items()}
                logger.info(f"Loaded page count cache: {len(self._cache)} entries")
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
                self._cache = {}

    def get(self, pdf_path: Path) -> Optional[int]:
        """Get cached page count if file hasn't changed."""
        key = str(pdf_path)
        if key in self._cache:
            count, cached_mtime = self._cache[key]
            try:
                current_mtime = pdf_path.stat().st_mtime
                if abs(current_mtime - cached_mtime) < 0.001:  # Allow small tolerance
                    return count
            except OSError:
                pass
        return None

    def set(self, pdf_path: Path, count: int):
        """Cache page count with file modification time."""
        try:
            mtime = pdf_path.stat().st_mtime
            self._cache[str(pdf_path)] = (count, mtime)
            self._dirty = True
        except OSError:
            pass

    def save(self):
        """Save cache to disk (atomic write)."""
        if not self._dirty:
            return

        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        temp = self.cache_file.with_suffix('.tmp')
        data = {k: list(v) for k, v in self._cache.items()}
        temp.write_text(json.dumps(data), encoding='utf-8')
        temp.replace(self.cache_file)
        self._dirty = False
        logger.info(f"Saved page count cache: {len(self._cache)} entries")

    def __len__(self) -> int:
        return len(self._cache)


# =============================================================================
# PDF Page Counting
# =============================================================================

def count_pdf_pages(pdf_path: Path, default_pages: int = 1) -> int:
    """
    Count the number of pages in a PDF file.

    Args:
        pdf_path: Path to the PDF file
        default_pages: Default page count if counting fails (default: 1)

    Returns:
        Number of pages, or default_pages if counting fails
    """
    if not PYMUPDF_AVAILABLE:
        return default_pages

    try:
        with fitz.open(str(pdf_path)) as doc:
            count = len(doc)
            return count if count > 0 else default_pages
    except Exception as e:
        logger.debug(f"Failed to count pages for {pdf_path}: {e}")
        return default_pages


def count_pdf_pages_batch(
    pdf_paths: List[Path],
    max_workers: int = None,
    show_progress: bool = True,
    default_pages: int = 1
) -> Dict[Path, int]:
    """
    Count pages for multiple PDFs in parallel using ThreadPoolExecutor.

    Args:
        pdf_paths: List of PDF file paths
        max_workers: Number of parallel workers (default: min(32, cpu_count * 4))
        show_progress: Whether to show progress bar
        default_pages: Default page count for PDFs that fail counting

    Returns:
        Dictionary mapping PDF paths to page counts
    """
    if not pdf_paths:
        return {}

    if max_workers is None:
        max_workers = min(32, (multiprocessing.cpu_count() or 1) * 4)

    results = {}
    failed_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {
            executor.submit(count_pdf_pages, p, default_pages): p
            for p in pdf_paths
        }

        iterator = as_completed(future_to_path)
        if show_progress and TQDM_AVAILABLE:
            iterator = tqdm(iterator, total=len(pdf_paths), desc="Counting pages", unit="pdf")

        for future in iterator:
            path = future_to_path[future]
            try:
                count = future.result()
                results[path] = count
                if count == default_pages and PYMUPDF_AVAILABLE:
                    failed_count += 1
            except Exception as e:
                logger.debug(f"Error counting pages for {path}: {e}")
                results[path] = default_pages
                failed_count += 1

    if failed_count > 0:
        logger.warning(f"Page counting failed for {failed_count}/{len(pdf_paths)} PDFs (using default: {default_pages} page(s))")

    return results


# =============================================================================
# Source Configuration Loading
# =============================================================================

def load_source_config(config_file: Path) -> List[PDFSource]:
    """
    Load PDF source configuration from YAML file.

    Example YAML format:
        sources:
          - name: government_cao
            path: /path/to/cao
            priority: 2
          - name: financial
            path: /path/to/financial
            priority: 1
            exclude_patterns:
              - '**/draft/**'
    """
    if not YAML_AVAILABLE:
        raise ImportError("PyYAML is required for source config. Install with: pip install pyyaml")

    with open(config_file, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    sources = []
    for source_data in data.get('sources', []):
        sources.append(PDFSource.from_dict(source_data))

    logger.info(f"Loaded {len(sources)} PDF sources from config")
    return sources


def sources_from_dirs(source_dirs: List[Path]) -> List[PDFSource]:
    """Create PDFSource objects from directory paths."""
    return [
        PDFSource(
            name=f"source_{i}",
            path=d,
            priority=1
        )
        for i, d in enumerate(source_dirs)
    ]


# =============================================================================
# Streaming PDF Discovery
# =============================================================================

def matches_exclude_pattern(pdf_path: Path, exclude_patterns: List[str]) -> bool:
    """Check if a path matches any exclude pattern."""
    path_str = str(pdf_path)
    for pattern in exclude_patterns:
        if fnmatch.fnmatch(path_str, pattern):
            return True
    return False


def discover_pdfs_streaming(
    sources: List[PDFSource],
    cache: PageCountCache,
    batch_size: int = 1000,
    max_workers: int = 32,
    completed_sources: Set[str] = None,
    default_pages: int = 1
) -> Generator[Tuple[Path, int, str], None, None]:
    """
    Discover PDFs with streaming page count (memory efficient).

    Uses batch processing for uncached PDFs and parallel page counting.
    Yields (pdf_path, page_count, source_name) tuples as they are discovered.

    Args:
        sources: List of PDFSource configurations
        cache: PageCountCache for cached page counts
        batch_size: Number of PDFs to process in each parallel batch
        max_workers: Number of parallel workers for page counting
        completed_sources: Set of source names to skip (for resume)
        default_pages: Default page count for PDFs that fail counting

    Yields:
        (pdf_path, page_count, source_name) tuples
    """
    if completed_sources is None:
        completed_sources = set()

    for source in sources:
        if source.name in completed_sources:
            logger.info(f"Skipping completed source: {source.name}")
            continue

        if not source.path.exists():
            logger.warning(f"Source directory does not exist: {source.path}")
            continue

        logger.info(f"Discovering PDFs from: {source.name} ({source.path})")
        batch = []
        source_pdf_count = 0
        source_cached_count = 0

        for pattern in source.include_patterns:
            logger.debug(f"  Searching pattern: {pattern}")
            for pdf_path in source.path.glob(pattern):
                if not pdf_path.is_file():
                    continue

                # Check exclude patterns
                if matches_exclude_pattern(pdf_path, source.exclude_patterns):
                    continue

                source_pdf_count += 1

                # Check cache first
                cached_count = cache.get(pdf_path)
                if cached_count is not None:
                    source_cached_count += 1
                    yield (pdf_path, cached_count, source.name)
                    continue

                batch.append(pdf_path)

                # Process batch when full
                if len(batch) >= batch_size:
                    counts = count_pdf_pages_batch(batch, max_workers, default_pages=default_pages)
                    for p, c in counts.items():
                        cache.set(p, c)
                        yield (p, c, source.name)
                    batch = []

        # Process remaining batch
        if batch:
            counts = count_pdf_pages_batch(batch, max_workers, default_pages=default_pages)
            for p, c in counts.items():
                cache.set(p, c)
                yield (p, c, source.name)

        # Log source summary
        if source_pdf_count > 0:
            logger.info(f"  Found {source_pdf_count} PDFs ({source_cached_count} from cache)")
        else:
            logger.warning(f"  No PDFs found in {source.path} (patterns: {source.include_patterns})")


# =============================================================================
# Manifest Creation with Streaming
# =============================================================================

def create_manifests_streaming(
    pdf_stream: Generator[Tuple[Path, int, str], None, None],
    ocr_max_pages: int,
    qa_max_pages: int,
    ocr_pages_per_job: int,
    qa_pages_per_job: int,
    ocr_max_jobs: int,
    qa_max_jobs: int,
    ocr_output_dir: str,
    qa_output_dir: str,
    manifest_dir: Path,
    ratio: float = 5.0,
    checkpoint: DiscoveryState = None,
    checkpoint_file: Path = None,
    checkpoint_interval: int = 10000
) -> Tuple[int, int, int, int, int]:
    """
    Create OCR and QA manifests using streaming approach.

    Maintains 5:1 ratio while writing manifests incrementally.

    Args:
        pdf_stream: Generator yielding (pdf_path, page_count, source_name)
        ocr_max_pages: Maximum total pages for OCR
        qa_max_pages: Maximum total pages for QA
        ocr_pages_per_job: Maximum pages per OCR job
        qa_pages_per_job: Maximum pages per QA job
        ocr_max_jobs: Maximum number of OCR jobs
        qa_max_jobs: Maximum number of QA jobs
        ocr_output_dir: Output directory for OCR results
        qa_output_dir: Output directory for QA results
        manifest_dir: Directory to write manifest files
        ratio: Target OCR:QA page ratio
        checkpoint: DiscoveryState for resume
        checkpoint_file: Path to save checkpoint
        checkpoint_interval: Save checkpoint every N PDFs

    Returns:
        (total_pdfs, ocr_pages, qa_pages, ocr_jobs, qa_jobs)
    """
    # OCR state
    ocr_job_id = (checkpoint.ocr_jobs_created if checkpoint else 0) + 1
    ocr_current_pdfs = []
    ocr_current_pages = 0
    ocr_total_pages = checkpoint.ocr_pages if checkpoint else 0

    # QA state
    qa_job_id = (checkpoint.qa_jobs_created if checkpoint else 0) + 1
    qa_current_pdfs = []
    qa_current_pages = 0
    qa_total_pages = checkpoint.qa_pages if checkpoint else 0

    total_pdfs = checkpoint.discovered_pdfs if checkpoint else 0
    completed_sources = set(checkpoint.completed_sources) if checkpoint else set()
    current_source = None

    def write_manifest(job_type: str, job_id: int, pdfs: List[Tuple[Path, int]],
                       total_pages: int, output_dir: str):
        """Write a single manifest file."""
        manifest = {
            "job_type": job_type,
            "job_id": job_id,
            "total_pages": total_pages,
            "output_dir": output_dir,
            "pdfs": [
                {"path": str(p), "total_pages": c, "page_range": "all"}
                for p, c in pdfs
            ],
            "created_at": datetime.now().isoformat()
        }
        manifest_file = manifest_dir / f"{job_type}_job_{job_id:02d}.json"
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        logger.info(f"Created manifest: {manifest_file} ({total_pages} pages, {len(pdfs)} PDFs)")

    # Process PDF stream
    iterator = pdf_stream
    if TQDM_AVAILABLE:
        iterator = tqdm(iterator, desc="Processing PDFs", unit="pdf")

    for pdf_path, page_count, source_name in iterator:
        total_pdfs += 1

        # Track source completion
        if current_source != source_name:
            if current_source is not None:
                completed_sources.add(current_source)
            current_source = source_name

        # Determine assignment based on ratio
        current_ratio = ocr_total_pages / max(qa_total_pages, 1)
        needs_ocr = current_ratio < ratio

        # Check limits and assign
        assigned = False

        if needs_ocr and ocr_total_pages + page_count <= ocr_max_pages and ocr_job_id <= ocr_max_jobs:
            # Assign to OCR
            if ocr_current_pages + page_count > ocr_pages_per_job and ocr_current_pdfs:
                # Write current OCR job
                write_manifest("ocr", ocr_job_id, ocr_current_pdfs, ocr_current_pages, ocr_output_dir)
                ocr_job_id += 1
                ocr_current_pdfs = []
                ocr_current_pages = 0

            if ocr_job_id <= ocr_max_jobs:
                ocr_current_pdfs.append((pdf_path, page_count))
                ocr_current_pages += page_count
                ocr_total_pages += page_count
                assigned = True

        if not assigned and qa_total_pages + page_count <= qa_max_pages and qa_job_id <= qa_max_jobs:
            # Assign to QA
            if qa_current_pages + page_count > qa_pages_per_job and qa_current_pdfs:
                # Write current QA job
                write_manifest("qa", qa_job_id, qa_current_pdfs, qa_current_pages, qa_output_dir)
                qa_job_id += 1
                qa_current_pdfs = []
                qa_current_pages = 0

            if qa_job_id <= qa_max_jobs:
                qa_current_pdfs.append((pdf_path, page_count))
                qa_current_pages += page_count
                qa_total_pages += page_count
                assigned = True

        if not assigned and ocr_total_pages + page_count <= ocr_max_pages and ocr_job_id <= ocr_max_jobs:
            # Fallback to OCR if QA is full
            if ocr_current_pages + page_count > ocr_pages_per_job and ocr_current_pdfs:
                write_manifest("ocr", ocr_job_id, ocr_current_pdfs, ocr_current_pages, ocr_output_dir)
                ocr_job_id += 1
                ocr_current_pdfs = []
                ocr_current_pages = 0

            if ocr_job_id <= ocr_max_jobs:
                ocr_current_pdfs.append((pdf_path, page_count))
                ocr_current_pages += page_count
                ocr_total_pages += page_count
                assigned = True

        # Periodic checkpoint
        if checkpoint_file and total_pdfs % checkpoint_interval == 0:
            state = DiscoveryState(
                completed_sources=list(completed_sources),
                discovered_pdfs=total_pdfs,
                ocr_pages=ocr_total_pages,
                qa_pages=qa_total_pages,
                ocr_jobs_created=ocr_job_id - 1,
                qa_jobs_created=qa_job_id - 1
            )
            state.save(checkpoint_file)

    # Add final source to completed
    if current_source is not None:
        completed_sources.add(current_source)

    # Write final manifests
    ocr_final_written = False
    if ocr_current_pdfs and ocr_job_id <= ocr_max_jobs:
        write_manifest("ocr", ocr_job_id, ocr_current_pdfs, ocr_current_pages, ocr_output_dir)
        ocr_final_written = True

    qa_final_written = False
    if qa_current_pdfs and qa_job_id <= qa_max_jobs:
        write_manifest("qa", qa_job_id, qa_current_pdfs, qa_current_pages, qa_output_dir)
        qa_final_written = True

    # Count actual jobs created
    # - If final manifest was written, ocr_job_id is the last job number
    # - If not written but streaming wrote manifests, ocr_job_id - 1 is the last
    # - If no manifests at all, return 0
    if ocr_final_written:
        ocr_jobs = ocr_job_id
    elif ocr_job_id > 1:
        ocr_jobs = ocr_job_id - 1
    else:
        ocr_jobs = 0

    if qa_final_written:
        qa_jobs = qa_job_id
    elif qa_job_id > 1:
        qa_jobs = qa_job_id - 1
    else:
        qa_jobs = 0

    return total_pdfs, ocr_total_pages, qa_total_pages, ocr_jobs, qa_jobs


# =============================================================================
# Main Function
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Split PDFs into non-overlapping job manifests for ABCI (optimized for millions of PDFs)"
    )

    # Source configuration
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--source_dirs",
        type=Path,
        nargs="+",
        help="Source directories containing PDFs"
    )
    source_group.add_argument(
        "--source_config",
        type=Path,
        help="YAML config file for PDF sources (alternative to --source_dirs)"
    )

    # Output configuration
    parser.add_argument(
        "--output_manifest_dir",
        type=Path,
        default=Path("./manifests"),
        help="Output directory for manifest files (default: ./manifests)"
    )

    # Page limits
    parser.add_argument(
        "--ocr_max_pages",
        type=int,
        default=100000,
        help="Maximum total pages for OCR (default: 100000)"
    )
    parser.add_argument(
        "--qa_max_pages",
        type=int,
        default=20000,
        help="Maximum total pages for QA (default: 20000)"
    )
    parser.add_argument(
        "--ocr_pages_per_job",
        type=int,
        default=5000,
        help="Maximum pages per OCR job (default: 5000)"
    )
    parser.add_argument(
        "--qa_pages_per_job",
        type=int,
        default=1000,
        help="Maximum pages per QA job (default: 1000)"
    )

    # Job limits
    parser.add_argument(
        "--ocr_max_jobs",
        type=int,
        default=20,
        help="Maximum number of OCR jobs (default: 20)"
    )
    parser.add_argument(
        "--qa_max_jobs",
        type=int,
        default=20,
        help="Maximum number of QA jobs (default: 20)"
    )

    # Output directories
    parser.add_argument(
        "--ocr_output_dir",
        type=str,
        default="./outputs/ocr_data",
        help="Output directory for OCR results"
    )
    parser.add_argument(
        "--qa_output_dir",
        type=str,
        default="./outputs/qa_data",
        help="Output directory for QA results"
    )

    # Ratio
    parser.add_argument(
        "--ratio",
        type=float,
        default=5.0,
        help="OCR:QA page ratio (default: 5.0 for 5:1)"
    )

    # Optimization options
    parser.add_argument(
        "--cache_file",
        type=Path,
        default=Path(".page_count_cache.json"),
        help="Path to page count cache file (default: .page_count_cache.json)"
    )
    parser.add_argument(
        "--checkpoint_file",
        type=Path,
        default=Path(".discovery_checkpoint.json"),
        help="Path to checkpoint file (default: .discovery_checkpoint.json)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Parallel workers for page counting (default: 32)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000,
        help="Batch size for parallel processing (default: 1000)"
    )
    parser.add_argument(
        "--no_cache",
        action="store_true",
        help="Disable page count caching"
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=10000,
        help="Save checkpoint every N PDFs (default: 10000)"
    )
    parser.add_argument(
        "--default_pages",
        type=int,
        default=1,
        help="Default page count for PDFs that fail page counting (default: 1)"
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.source_dirs and not args.source_config:
        parser.error("Either --source_dirs or --source_config must be provided")

    # Create output directory
    args.output_manifest_dir.mkdir(parents=True, exist_ok=True)

    # Load sources
    if args.source_config:
        sources = load_source_config(args.source_config)
    else:
        sources = sources_from_dirs(args.source_dirs)

    # Initialize cache
    if args.no_cache:
        cache = PageCountCache(Path(os.devnull))  # Dummy cache
    else:
        cache = PageCountCache(args.cache_file)

    # Load checkpoint if resuming
    checkpoint = None
    if args.resume:
        checkpoint = DiscoveryState.load(args.checkpoint_file)

    logger.info("=" * 70)
    logger.info("PDF Splitter for ABCI Jobs (Optimized)")
    logger.info("=" * 70)

    # Warn about missing PyMuPDF
    if not PYMUPDF_AVAILABLE:
        logger.warning("PyMuPDF not available - using default page count for all PDFs")
        logger.warning("Install with: pip install pymupdf")
    logger.info(f"Sources: {len(sources)} configured")
    for s in sources:
        logger.info(f"  - {s.name}: {s.path} (priority: {s.priority})")
    logger.info(f"Manifest output: {args.output_manifest_dir}")
    logger.info(f"OCR: max {args.ocr_max_pages} pages, {args.ocr_pages_per_job}/job, max {args.ocr_max_jobs} jobs")
    logger.info(f"QA: max {args.qa_max_pages} pages, {args.qa_pages_per_job}/job, max {args.qa_max_jobs} jobs")
    logger.info(f"Target ratio: {args.ratio}:1 (OCR:QA)")
    logger.info(f"Workers: {args.workers}, Batch size: {args.batch_size}")
    logger.info(f"Cache: {'disabled' if args.no_cache else str(args.cache_file)} ({len(cache)} entries)")
    if args.resume and checkpoint:
        logger.info(f"Resuming: {checkpoint.discovered_pdfs} PDFs already processed")
    logger.info("=" * 70)

    # Create PDF stream
    completed_sources = set(checkpoint.completed_sources) if checkpoint else set()
    pdf_stream = discover_pdfs_streaming(
        sources=sources,
        cache=cache,
        batch_size=args.batch_size,
        max_workers=args.workers,
        completed_sources=completed_sources,
        default_pages=args.default_pages
    )

    # Create manifests with streaming
    total_pdfs, ocr_pages, qa_pages, ocr_jobs, qa_jobs = create_manifests_streaming(
        pdf_stream=pdf_stream,
        ocr_max_pages=args.ocr_max_pages,
        qa_max_pages=args.qa_max_pages,
        ocr_pages_per_job=args.ocr_pages_per_job,
        qa_pages_per_job=args.qa_pages_per_job,
        ocr_max_jobs=args.ocr_max_jobs,
        qa_max_jobs=args.qa_max_jobs,
        ocr_output_dir=args.ocr_output_dir,
        qa_output_dir=args.qa_output_dir,
        manifest_dir=args.output_manifest_dir,
        ratio=args.ratio,
        checkpoint=checkpoint,
        checkpoint_file=args.checkpoint_file,
        checkpoint_interval=args.checkpoint_interval
    )

    # Save cache
    cache.save()

    # Write summary
    summary = {
        "created_at": datetime.now().isoformat(),
        "sources": [{"name": s.name, "path": str(s.path)} for s in sources],
        "total_pdfs_found": total_pdfs,
        "total_pages_found": ocr_pages + qa_pages,
        "ocr": {
            "total_pages": ocr_pages,
            "num_jobs": ocr_jobs,
            "output_dir": args.ocr_output_dir
        },
        "qa": {
            "total_pages": qa_pages,
            "num_jobs": qa_jobs,
            "output_dir": args.qa_output_dir
        },
        "actual_ratio": ocr_pages / max(qa_pages, 1),
        "optimization": {
            "workers": args.workers,
            "batch_size": args.batch_size,
            "cache_entries": len(cache)
        }
    }

    summary_file = args.output_manifest_dir / "summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    # Clean up checkpoint on success
    if args.checkpoint_file.exists():
        args.checkpoint_file.unlink()
        logger.info("Checkpoint file removed (completed successfully)")

    logger.info("=" * 70)
    logger.info("Summary")
    logger.info("=" * 70)
    logger.info(f"Total PDFs: {total_pdfs}")
    logger.info(f"Total pages: {ocr_pages + qa_pages}")
    logger.info(f"OCR: {ocr_pages} pages, {ocr_jobs} jobs")
    logger.info(f"QA: {qa_pages} pages, {qa_jobs} jobs")
    logger.info(f"Actual ratio: {ocr_pages / max(qa_pages, 1):.2f}:1")
    logger.info(f"Cache entries: {len(cache)}")
    logger.info(f"Summary file: {summary_file}")
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    exit(main())
