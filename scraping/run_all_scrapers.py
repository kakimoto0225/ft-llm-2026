"""
Batch runner for all scraping scripts in scrapers/mof, scrapers/fsa, and scrapers/cao.
Executes all .py files simultaneously using concurrent.futures.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime


def get_all_scripts(base_dir: Path, subdirs: list[str]) -> list[Path]:
    """Collect all .py files from specified subdirectories."""
    scripts = []
    for subdir in subdirs:
        dir_path = base_dir / subdir
        if dir_path.exists():
            for file in dir_path.glob("*.py"):
                # Exclude __init__.py and this runner script
                if file.name.startswith("__") or file.name == "run_all_scrapers.py":
                    continue
                scripts.append(file)
    return scripts


def run_script(script_path: Path) -> dict:
    """Run a single Python script and return the result."""
    start_time = datetime.now()
    try:
        # Set environment for proper UTF-8 encoding on Windows
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-u", str(script_path)],
            capture_output=True,
            text=True,
            cwd=script_path.parent,
            timeout=3600,  # 1 hour timeout per script
            env=env,
            encoding="utf-8",
            errors="replace"
        )
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        return {
            "script": script_path.name,
            "directory": script_path.parent.name,
            "success": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "duration": duration
        }
    except subprocess.TimeoutExpired:
        return {
            "script": script_path.name,
            "directory": script_path.parent.name,
            "success": False,
            "returncode": -1,
            "stdout": "",
            "stderr": "Script timed out after 1 hour",
            "duration": 3600
        }
    except Exception as e:
        return {
            "script": script_path.name,
            "directory": script_path.parent.name,
            "success": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(e),
            "duration": 0
        }


def main():
    base_dir = Path(__file__).parent
    subdirs = ["scrapers/mof", "scrapers/fsa", "scrapers/cao"]

    # Collect all scripts
    scripts = get_all_scripts(base_dir, subdirs)

    if not scripts:
        print("No scripts found to execute.")
        return

    print("=" * 60)
    print(f"Starting batch execution at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"\nFound {len(scripts)} scripts to execute:\n")

    for subdir in subdirs:
        subdir_path = base_dir / subdir
        subdir_scripts = [s for s in scripts if s.parent == subdir_path]
        label = subdir.replace("scrapers/", "").upper()
        if subdir_scripts:
            print(f"  [{label}] ({len(subdir_scripts)} scripts)")
            for script in subdir_scripts:
                print(f"    - {script.name}")

    print("\n" + "=" * 60)
    print("Executing all scripts simultaneously...")
    print("=" * 60 + "\n")

    # Execute all scripts simultaneously
    results = []
    with ThreadPoolExecutor(max_workers=len(scripts)) as executor:
        future_to_script = {executor.submit(run_script, script): script for script in scripts}

        for future in as_completed(future_to_script):
            result = future.result()
            results.append(result)

            status = "OK" if result["success"] else "FAILED"
            print(f"[{status}] {result['directory']}/{result['script']} ({result['duration']:.1f}s)")

            if not result["success"] and result["stderr"]:
                # Print last few lines of error (where the actual exception is)
                error_lines = result["stderr"].strip().split("\n")
                # Show last 5 lines to capture the actual error message
                for line in error_lines[-5:]:
                    print(f"       {line}")

    # Summary
    print("\n" + "=" * 60)
    print("EXECUTION SUMMARY")
    print("=" * 60)

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    print(f"\nTotal scripts: {len(results)}")
    print(f"Successful:    {len(successful)}")
    print(f"Failed:        {len(failed)}")

    if failed:
        print("\nFailed scripts:")
        for r in failed:
            print(f"  - {r['directory']}/{r['script']}")

    total_duration = sum(r["duration"] for r in results)
    max_duration = max(r["duration"] for r in results) if results else 0

    print(f"\nTotal execution time (parallel): {max_duration:.1f}s")
    print(f"Total execution time (if sequential): {total_duration:.1f}s")
    print(f"Time saved by parallel execution: {total_duration - max_duration:.1f}s")

    print("\n" + "=" * 60)
    print(f"Finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Return exit code based on results
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
