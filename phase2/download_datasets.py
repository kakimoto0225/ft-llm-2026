#!/usr/bin/env python3
"""
Dataset download script for Phase 2 data augmentation
Downloads datasets from HuggingFace to specified directories
"""

from datasets import load_dataset
import os
import sys

def download_dataset(dataset_name, output_path, split=None, config=None):
    """Download a dataset from HuggingFace and save to disk"""
    print(f"\n{'='*60}")
    print(f"Downloading: {dataset_name}")
    print(f"Output path: {output_path}")
    print(f"{'='*60}\n")

    try:
        # Ensure output directory exists
        os.makedirs(output_path, exist_ok=True)

        # Load dataset with optional config
        if config:
            dataset = load_dataset(dataset_name, config, trust_remote_code=True)
        else:
            dataset = load_dataset(dataset_name, trust_remote_code=True)

        # Save to disk
        dataset.save_to_disk(output_path)

        print(f"✓ Successfully downloaded {dataset_name}")
        print(f"  Saved to: {output_path}")

        # Print dataset info
        if hasattr(dataset, 'keys'):
            print(f"  Splits: {list(dataset.keys())}")
            for split_name in dataset.keys():
                print(f"    - {split_name}: {len(dataset[split_name])} examples")

        return True

    except Exception as e:
        print(f"✗ Error downloading {dataset_name}: {str(e)}")
        return False

def main():
    base_sft_path = "{REPO_ROOT}/phase2/SFT/dataset"
    base_dpo_path = "{REPO_ROOT}/phase2/DPO/dataset/source"

    # Define datasets to download
    datasets = [
        # SFT Datasets
        {
            "name": "sbintuitions/MGSM_ja",
            "path": os.path.join(base_sft_path, "mgsm_ja"),
            "config": None
        },
        {
            "name": "TIGER-Lab/MathInstruct",
            "path": os.path.join(base_sft_path, "math_instruct"),
            "config": None
        },
        {
            "name": "nvidia/OpenMathReasoning",
            "path": os.path.join(base_sft_path, "open_math_reasoning"),
            "config": None
        },
        {
            "name": "open-r1/OpenR1-Math-220k",
            "path": os.path.join(base_sft_path, "openr1_math"),
            "config": None
        },
        {
            "name": "microsoft/orca-math-word-problems-200k",
            "path": os.path.join(base_sft_path, "orca_math"),
            "config": None
        },
        {
            "name": "AI-MO/NuminaMath-1.5",
            "path": os.path.join(base_sft_path, "numina_math"),
            "config": None
        },
        # DPO Datasets
        {
            "name": "HuggingFaceH4/ultrafeedback_binarized",
            "path": os.path.join(base_dpo_path, "ultrafeedback_binarized"),
            "config": None
        },
        {
            "name": "argilla/OpenHermes2.5-dpo-binarized-alpha",
            "path": os.path.join(base_dpo_path, "openhermes_dpo"),
            "config": None
        }
    ]

    # Track results
    results = []

    # Download each dataset
    for i, dataset_info in enumerate(datasets, 1):
        print(f"\n[{i}/{len(datasets)}] Processing {dataset_info['name']}...")
        success = download_dataset(
            dataset_info['name'],
            dataset_info['path'],
            config=dataset_info['config']
        )
        results.append({
            "name": dataset_info['name'],
            "success": success,
            "path": dataset_info['path']
        })

    # Print summary
    print(f"\n{'='*60}")
    print("DOWNLOAD SUMMARY")
    print(f"{'='*60}\n")

    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful

    print(f"Total datasets: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}\n")

    if failed > 0:
        print("Failed downloads:")
        for r in results:
            if not r['success']:
                print(f"  ✗ {r['name']}")

    print("\nAll downloads completed!")

    # Exit with error code if any downloads failed
    sys.exit(0 if failed == 0 else 1)

if __name__ == "__main__":
    main()
