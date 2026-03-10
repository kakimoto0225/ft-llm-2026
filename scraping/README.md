# PDF Scraping

> [Japanese README / 日本語版 README はこちら](./README_ja.md)

## Overview

Downloads PDF documents from Japanese government websites (CAO, FSA, MOF) using high-performance async scraping with support for hundreds of thousands of concurrent downloads.

## Prerequisites

- Python 3.10+
- `aiohttp` - Async HTTP client
- `beautifulsoup4` - HTML parsing
- `uvloop` (optional, Linux only) - Faster event loop
- `requests` - Sync HTTP client (used by individual scrapers)
- `tqdm` - Progress bars

Optional (improves performance):
- `aiohttp_retry` - Retry support for aiohttp
- `aiofiles` - Async file I/O
- `aiometer` - Async rate limiting
- `aiolimiter` - Token bucket rate limiter

## Setup

```bash
pip install -r requirements.txt
# Optional: faster async on Linux
pip install uvloop aiohttp_retry aiofiles aiometer aiolimiter
```

## Usage

### Main Scraper (run_scraping.py)

General-purpose async PDF scraper with rate limiting and checkpoint support.

```bash
# Run all sites
python run_scraping.py

# Run a single site
python run_scraping.py --site FSA

# Limit URLs for testing
python run_scraping.py --max-urls 1000

# Collect URLs only (no download)
python run_scraping.py --collect-only --save-urls urls.json

# Resume interrupted download from URL file
python run_scraping.py --urls-file urls.json --resume

# Dry run (show what would be done)
python run_scraping.py --dry-run
```

### Specified PDFs (run_scraping_specified.py)

Downloads PDFs from predefined seed URLs in CAO/FSA/MOF scraper configurations. Designed for Phase 2 domain-specific QA fine-tuning data.

```bash
# Download all specified PDFs
python run_scraping_specified.py

# Target a single agency
python run_scraping_specified.py --site FSA

# ABCI mode (uses ABCI-specific paths)
python run_scraping_specified.py --abci-mode

# List URLs without downloading
python run_scraping_specified.py --list-only
```

### Two-Stage Pipeline (run_scraping_other.py)

Orchestrates a full two-stage pipeline: (1) download specified PDFs via individual scrapers, (2) download remaining PDFs with duplicate detection.

```bash
# Run full pipeline
python run_scraping_other.py

# Skip Stage 1 (individual scrapers), run only Stage 2
python run_scraping_other.py --skip-stage1

# Skip Stage 2, run only Stage 1
python run_scraping_other.py --skip-stage2

# Collect URLs only in Stage 2
python run_scraping_other.py --collect-only
```

### Batch Runner (run_all_scrapers.py)

Executes all individual scraper scripts in `scrapers/mof`, `scrapers/fsa`, and `scrapers/cao` simultaneously using thread pool concurrency.

```bash
python run_all_scrapers.py
```

## Arguments

### run_scraping.py

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--site` | str | `all` | Site to scrape: `FSA`, `MOF`, `CAO`, or `all` |
| `--output-dir` | Path | `./pdf_downloads` | Output directory for PDFs |
| `--max-urls` | int | None | Maximum URLs to process (for testing) |
| `--max-concurrent` | int | `192` | Maximum concurrent downloads |
| `--requests-per-second` | float | `30.0` | Requests per second per site |
| `--resume` | flag | - | (No-op: resume is automatic via StateManager) |
| `--collect-only` | flag | - | Only collect URLs, do not download |
| `--urls-file` | Path | None | Load URLs from JSON file instead of collecting |
| `--save-urls` | Path | None | Save collected URLs to JSON file |
| `--dry-run` | flag | - | Show what would be done without downloading |

### run_scraping_specified.py

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--site` | str | `all` | Site to scrape: `CAO`, `FSA`, `MOF`, or `all` |
| `--output-dir` | Path | `./data/pdf_downloads/specified_pdfs` | Output directory |
| `--max-urls` | int | None | Maximum URLs to process (for testing) |
| `--max-concurrent` | int | `50` | Maximum concurrent downloads |
| `--max-depth` | int | `10` | Maximum crawl depth |
| `--list-only` | flag | - | Only collect URLs, do not download |
| `--save-urls` | Path | None | Save collected URLs to JSON file |
| `--abci-mode` | flag | - | Use ABCI-specific paths and settings |

### run_scraping_other.py

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--site` | str | `all` | Site to scrape: `CAO`, `FSA`, `MOF`, or `all` |
| `--output-dir` | Path | `./pdf_downloads/other_pdfs` | Output directory for other PDFs |
| `--max-depth` | int | `10` | Maximum crawl depth for Stage 2 |
| `--max-urls` | int | None | Maximum URLs to process in Stage 2 |
| `--max-concurrent` | int | `50` | Maximum concurrent downloads |
| `--skip-stage1` | flag | - | Skip Stage 1 (run_all_scrapers.py) |
| `--skip-stage2` | flag | - | Skip Stage 2 (run_task2_other.py) |
| `--collect-only` | flag | - | Only collect URLs in Stage 2 |
| `--save-urls` | Path | None | Save collected URLs to JSON file |
| `--save-skip-log` | Path | None | Save log of skipped files to JSON |
| `--abci-mode` | flag | - | Use ABCI-specific paths and settings |

## Output

```
pdf_downloads/
  {agency}/
    *.pdf                      # Downloaded PDF files
  .download_state.json         # Resume state file
  failed_urls.json             # Failed URLs for retry (if any)
```

For `run_scraping_specified.py`:

```
data/pdf_downloads/specified_pdfs/
  {agency}/{scraper_name}/
    *.pdf
  url_manifest.json            # URL manifest with metadata
```

## Notes

- Built-in rate limiting (default: 30 req/sec per site for main scraper, 20 req/sec for specified scraper). Do not increase beyond server capacity.
- Checkpoint/resume support via `.download_state.json` -- re-running the same command will skip already-downloaded files.
- Failed URLs are saved to `failed_urls.json`. **Note**: The retry via `--urls-file` has a known JSON key mismatch (`failed_urls` vs `all_urls`). Manual key renaming is required before retry.
- `uvloop` is automatically used on Linux for improved async performance.
- The `run_all_scrapers.py` batch runner has a 1-hour timeout per individual scraper script.
