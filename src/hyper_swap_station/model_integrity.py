"""
Model Integrity Verification System for Hyper-Swap Inference Station.

Implements checksum validation and error handling for downloaded models.
Requirements: 1.5
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class FileIntegrityResult:
    """Result of a single file integrity check."""
    filepath: Path
    expected_hash: Optional[str]
    actual_hash: str
    is_valid: bool
    error: Optional[str] = None


@dataclass
class ModelIntegrityResult:
    """Result of model integrity verification."""
    model_name: str
    model_path: Path
    is_complete: bool
    is_valid: bool
    file_results: list[FileIntegrityResult]
    missing_files: list[str]
    error: Optional[str] = None


def compute_sha256(filepath: Path, chunk_size: int = 8192) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def load_checksums(model_path: Path) -> dict[str, str]:
    """
    Load checksums from model directory.
    
    Hugging Face models may include a checksums file or we can use
    the .huggingface/download metadata.
    """
    checksums = {}
    
    # Check for Hugging Face download metadata
    hf_cache_dir = model_path / ".cache" / "huggingface"
    if hf_cache_dir.exists():
        for meta_file in hf_cache_dir.glob("*.json"):
            try:
                with open(meta_file) as f:
                    meta = json.load(f)
                    if "etag" in meta:
                        # Use etag as a form of checksum
                        filename = meta_file.stem
                        checksums[filename] = meta["etag"]
            except (json.JSONDecodeError, KeyError):
                continue
    
    # Check for explicit checksums file
    checksums_file = model_path / "checksums.sha256"
    if checksums_file.exists():
        with open(checksums_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split()
                    if len(parts) >= 2:
                        hash_value, filename = parts[0], parts[-1]
                        checksums[filename] = hash_value
    
    return checksums


def get_required_files(model_path: Path) -> list[str]:
    """
    Get list of required files for a model.
    
    For safetensor-based models, we need at minimum:
    - At least one .safetensors file
    - config.json (model configuration)
    - tokenizer files (tokenizer.json or tokenizer_config.json)
    """
    required_patterns = [
        "*.safetensors",
        "config.json",
    ]
    
    # Check for tokenizer files (at least one should exist)
    tokenizer_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
    ]
    
    found_files = []
    
    # Check safetensors
    safetensor_files = list(model_path.glob("*.safetensors"))
    if safetensor_files:
        found_files.extend([f.name for f in safetensor_files])
    
    # Check config
    if (model_path / "config.json").exists():
        found_files.append("config.json")
    
    # Check tokenizer
    for tok_file in tokenizer_files:
        if (model_path / tok_file).exists():
            found_files.append(tok_file)
            break
    
    return found_files


def verify_file_integrity(
    filepath: Path,
    expected_hash: Optional[str] = None
) -> FileIntegrityResult:
    """
    Verify integrity of a single file.
    
    If expected_hash is provided, validates against it.
    Otherwise, just computes and returns the hash.
    """
    try:
        if not filepath.exists():
            return FileIntegrityResult(
                filepath=filepath,
                expected_hash=expected_hash,
                actual_hash="",
                is_valid=False,
                error="File does not exist"
            )
        
        if not filepath.is_file():
            return FileIntegrityResult(
                filepath=filepath,
                expected_hash=expected_hash,
                actual_hash="",
                is_valid=False,
                error="Path is not a file"
            )
        
        # Check file size (incomplete downloads often have 0 bytes)
        if filepath.stat().st_size == 0:
            return FileIntegrityResult(
                filepath=filepath,
                expected_hash=expected_hash,
                actual_hash="",
                is_valid=False,
                error="File is empty (incomplete download)"
            )
        
        actual_hash = compute_sha256(filepath)
        
        if expected_hash:
            is_valid = actual_hash == expected_hash
        else:
            # No expected hash, consider valid if file exists and is non-empty
            is_valid = True
        
        return FileIntegrityResult(
            filepath=filepath,
            expected_hash=expected_hash,
            actual_hash=actual_hash,
            is_valid=is_valid,
            error=None if is_valid else "Hash mismatch"
        )
    
    except PermissionError:
        return FileIntegrityResult(
            filepath=filepath,
            expected_hash=expected_hash,
            actual_hash="",
            is_valid=False,
            error="Permission denied"
        )
    except OSError as e:
        return FileIntegrityResult(
            filepath=filepath,
            expected_hash=expected_hash,
            actual_hash="",
            is_valid=False,
            error=f"OS error: {e}"
        )


def verify_model_integrity(model_path: Path) -> ModelIntegrityResult:
    """
    Verify integrity of a downloaded model.
    
    Checks:
    1. Required files are present (safetensors, config, tokenizer)
    2. Files are not empty (incomplete downloads)
    3. Checksums match if available
    
    Requirements: 1.5
    """
    model_name = model_path.name
    
    if not model_path.exists():
        return ModelIntegrityResult(
            model_name=model_name,
            model_path=model_path,
            is_complete=False,
            is_valid=False,
            file_results=[],
            missing_files=["<entire model directory>"],
            error="Model directory does not exist"
        )
    
    # Load any available checksums
    checksums = load_checksums(model_path)
    
    # Check for required files
    missing_files = []
    file_results = []
    
    # Must have at least one safetensor file
    safetensor_files = list(model_path.glob("*.safetensors"))
    if not safetensor_files:
        missing_files.append("*.safetensors (no safetensor files found)")
    
    # Must have config.json
    if not (model_path / "config.json").exists():
        missing_files.append("config.json")
    
    # Must have tokenizer files
    tokenizer_files = ["tokenizer.json", "tokenizer_config.json", "tokenizer.model"]
    has_tokenizer = any((model_path / f).exists() for f in tokenizer_files)
    if not has_tokenizer:
        missing_files.append("tokenizer files (tokenizer.json or tokenizer_config.json)")
    
    # Verify all safetensor files
    for sf_file in safetensor_files:
        expected_hash = checksums.get(sf_file.name)
        result = verify_file_integrity(sf_file, expected_hash)
        file_results.append(result)
    
    # Verify config.json
    config_path = model_path / "config.json"
    if config_path.exists():
        result = verify_file_integrity(config_path, checksums.get("config.json"))
        file_results.append(result)
    
    # Verify tokenizer files
    for tok_file in tokenizer_files:
        tok_path = model_path / tok_file
        if tok_path.exists():
            result = verify_file_integrity(tok_path, checksums.get(tok_file))
            file_results.append(result)
    
    # Determine overall status
    is_complete = len(missing_files) == 0
    is_valid = is_complete and all(r.is_valid for r in file_results)
    
    return ModelIntegrityResult(
        model_name=model_name,
        model_path=model_path,
        is_complete=is_complete,
        is_valid=is_valid,
        file_results=file_results,
        missing_files=missing_files,
        error=None if is_valid else "Model verification failed"
    )


def verify_all_models(models_dir: Path) -> dict[str, ModelIntegrityResult]:
    """
    Verify integrity of all models in a directory.
    
    Returns a dictionary mapping model names to their verification results.
    """
    results = {}
    
    if not models_dir.exists():
        return results
    
    for model_path in models_dir.iterdir():
        if model_path.is_dir() and not model_path.name.startswith("."):
            results[model_path.name] = verify_model_integrity(model_path)
    
    return results
