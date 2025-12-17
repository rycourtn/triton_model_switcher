#!/usr/bin/env python3
"""
Model Integrity Verification CLI for Hyper-Swap Inference Station.

Verifies downloaded models have complete files and valid checksums.
Requirements: 1.5
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hyper_swap_station.model_integrity import (
    verify_all_models,
    verify_model_integrity,
    ModelIntegrityResult,
)


def print_result(result: ModelIntegrityResult) -> None:
    """Print verification result for a model."""
    status = "✓" if result.is_valid else "✗"
    print(f"\n{status} Model: {result.model_name}")
    print(f"  Path: {result.model_path}")
    print(f"  Complete: {result.is_complete}")
    print(f"  Valid: {result.is_valid}")
    
    if result.missing_files:
        print("  Missing files:")
        for f in result.missing_files:
            print(f"    - {f}")
    
    if result.file_results:
        print("  File verification:")
        for fr in result.file_results:
            file_status = "✓" if fr.is_valid else "✗"
            print(f"    {file_status} {fr.filepath.name}")
            if fr.error:
                print(f"      Error: {fr.error}")
    
    if result.error:
        print(f"  Error: {result.error}")


def main() -> int:
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Verify integrity of downloaded AI models"
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path.home() / "models",
        help="Directory containing downloaded models"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Verify a specific model by name"
    )
    
    args = parser.parse_args()
    
    if args.model:
        model_path = args.models_dir / args.model
        result = verify_model_integrity(model_path)
        print_result(result)
        return 0 if result.is_valid else 1
    else:
        results = verify_all_models(args.models_dir)
        
        if not results:
            print(f"No models found in {args.models_dir}")
            return 1
        
        all_valid = True
        for result in results.values():
            print_result(result)
            if not result.is_valid:
                all_valid = False
        
        print("\n" + "=" * 50)
        if all_valid:
            print("✓ All models verified successfully!")
            return 0
        else:
            print("✗ Some models failed verification")
            return 1


if __name__ == "__main__":
    sys.exit(main())
