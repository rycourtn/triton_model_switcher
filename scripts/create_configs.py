#!/usr/bin/env python3
"""
Model Configurator for Hyper-Swap Inference Station

Generates Triton Inference Server configuration files for downloaded models.
Creates the required directory structure and config.pbtxt files with vLLM backend.

Requirements: 2.7
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional


# Default configuration values
DEFAULT_MODELS_DIR = os.path.expanduser("~/models")
DEFAULT_TRITON_MODELS_DIR = os.path.expanduser("~/models")  # Same dir, Triton structure alongside


# Maximum context length to use (cap to prevent OOM on smaller GPUs)
# Llama 3.1 supports 128K but requires ~40GB+ VRAM for full context
MAX_MODEL_LEN_CAP = 8192


def get_model_metadata(model_dir: Path) -> dict:
    """
    Extract model metadata from config.json if available.
    
    Args:
        model_dir: Path to the model directory
        
    Returns:
        Dictionary with model metadata
    """
    config_path = model_dir / "config.json"
    metadata = {
        "name": model_dir.name,
        "max_model_len": 4096,  # Default context length
        "dtype": "auto",
    }
    
    if config_path.exists():
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
                # Extract relevant fields
                if "max_position_embeddings" in config:
                    # Cap max_model_len to prevent OOM errors
                    model_max = config["max_position_embeddings"]
                    metadata["max_model_len"] = min(model_max, MAX_MODEL_LEN_CAP)
                if "torch_dtype" in config:
                    metadata["dtype"] = config["torch_dtype"]
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not parse config.json for {model_dir.name}: {e}")
    
    return metadata


def generate_config_pbtxt(model_name: str, model_path: str, metadata: dict) -> str:
    """
    Generate Triton config.pbtxt content for a vLLM model.
    
    Args:
        model_name: Name of the model for Triton
        model_path: Path to the model files
        metadata: Model metadata dictionary
        
    Returns:
        String content for config.pbtxt
    """
    # Triton config.pbtxt with vLLM backend
    # model_transaction_policy { decoupled: True } is required for explicit control mode
    config = f'''name: "{model_name}"
backend: "vllm"

# Required for explicit model control mode
model_transaction_policy {{
  decoupled: True
}}

# Instance configuration - single GPU
instance_group [
  {{
    count: 1
    kind: KIND_GPU
    gpus: [0]
  }}
]

# vLLM specific parameters
parameters {{
  key: "model"
  value: {{
    string_value: "{model_path}"
  }}
}}

parameters {{
  key: "dtype"
  value: {{
    string_value: "{metadata.get('dtype', 'auto')}"
  }}
}}

parameters {{
  key: "max_model_len"
  value: {{
    string_value: "{metadata.get('max_model_len', 4096)}"
  }}
}}

parameters {{
  key: "gpu_memory_utilization"
  value: {{
    string_value: "0.85"
  }}
}}

parameters {{
  key: "disable_log_requests"
  value: {{
    string_value: "true"
  }}
}}

parameters {{
  key: "enforce_eager"
  value: {{
    string_value: "true"
  }}
}}
'''
    return config


def generate_model_json(source_model_name: str, metadata: dict) -> dict:
    """
    Generate model.json content for vLLM backend.
    
    This file is required by Triton's vLLM backend and contains
    the engine arguments for model loading.
    
    Note: The path uses /models/ which is the container mount point,
    not the host path. Triton runs in Docker with models mounted at /models.
    
    Args:
        source_model_name: Name of the source model directory
        metadata: Model metadata dictionary
        
    Returns:
        Dictionary for model.json
    """
    # Use container path /models/{model_name} since Triton runs in Docker
    container_model_path = f"/models/{source_model_name}"
    
    return {
        "model": container_model_path,
        "disable_log_requests": True,
        "gpu_memory_utilization": 0.85,
        "dtype": metadata.get("dtype", "auto"),
        "max_model_len": metadata.get("max_model_len", 4096),
        "enforce_eager": True,  # Skip CUDA graph warmup for faster model loading
    }


def create_triton_model_structure(
    model_name: str,
    source_model_path: Path,
    triton_models_dir: Path,
    metadata: dict
) -> Path:
    """
    Create Triton directory structure for a model.
    
    Structure: /models/{name}/1/model.json
    With config.pbtxt at /models/{name}/config.pbtxt
    
    Args:
        model_name: Name for the Triton model
        source_model_path: Path to the source model files
        triton_models_dir: Base directory for Triton models
        metadata: Model metadata
        
    Returns:
        Path to the created model directory
    """
    # Create Triton model directory structure
    model_dir = triton_models_dir / model_name
    version_dir = model_dir / "1"
    
    # Create directories
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate config.pbtxt
    config_content = generate_config_pbtxt(
        model_name=model_name,
        model_path=str(source_model_path),
        metadata=metadata
    )
    
    # Write config.pbtxt
    config_path = model_dir / "config.pbtxt"
    with open(config_path, "w") as f:
        f.write(config_content)
    
    # Generate and write model.json (required by vLLM backend)
    # Use the original model directory name (with hyphens) for the container path
    model_json_content = generate_model_json(source_model_path.name, metadata)
    model_json_path = version_dir / "model.json"
    with open(model_json_path, "w") as f:
        json.dump(model_json_content, f, indent=2)
    
    print(f"Created Triton config for {model_name}:")
    print(f"  Directory: {model_dir}")
    print(f"  Config: {config_path}")
    print(f"  Model JSON: {model_json_path}")
    
    return model_dir


def discover_models(models_dir: Path) -> list[Path]:
    """
    Discover downloaded models in the models directory.
    
    A valid model directory contains safetensor files.
    
    Args:
        models_dir: Base directory containing downloaded models
        
    Returns:
        List of paths to valid model directories
    """
    models = []
    
    if not models_dir.exists():
        return models
    
    for item in models_dir.iterdir():
        if item.is_dir():
            # Check if directory contains safetensor files
            safetensors = list(item.glob("*.safetensors"))
            if safetensors:
                models.append(item)
    
    return models


def sanitize_model_name(name: str) -> str:
    """
    Sanitize model name for Triton compatibility.
    
    Triton model names should be alphanumeric with underscores.
    
    Args:
        name: Original model directory name
        
    Returns:
        Sanitized model name
    """
    # Replace hyphens with underscores, remove other special chars
    sanitized = name.replace("-", "_")
    # Keep only alphanumeric and underscores
    sanitized = "".join(c if c.isalnum() or c == "_" else "_" for c in sanitized)
    return sanitized


def main():
    parser = argparse.ArgumentParser(
        description="Generate Triton configuration files for downloaded models"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=DEFAULT_MODELS_DIR,
        help=f"Directory containing downloaded models (default: {DEFAULT_MODELS_DIR})"
    )
    parser.add_argument(
        "--triton-dir",
        type=str,
        default=None,
        help="Output directory for Triton model structure (default: same as models-dir)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Specific model to configure (default: all discovered models)"
    )
    
    args = parser.parse_args()
    
    models_dir = Path(args.models_dir)
    triton_dir = Path(args.triton_dir) if args.triton_dir else models_dir
    
    print(f"Model Configurator for Hyper-Swap Inference Station")
    print(f"=" * 50)
    print(f"Models directory: {models_dir}")
    print(f"Triton output directory: {triton_dir}")
    print()
    
    # Discover or select models
    if args.model:
        model_path = models_dir / args.model
        if not model_path.exists():
            print(f"Error: Model directory not found: {model_path}")
            sys.exit(1)
        models = [model_path]
    else:
        models = discover_models(models_dir)
    
    if not models:
        print("No models found to configure.")
        print("Run download_models.sh first to download models.")
        sys.exit(1)
    
    print(f"Found {len(models)} model(s) to configure:")
    for model in models:
        print(f"  - {model.name}")
    print()
    
    # Create Triton configurations
    configured = []
    failed = []
    
    for model_path in models:
        try:
            model_name = sanitize_model_name(model_path.name)
            metadata = get_model_metadata(model_path)
            
            create_triton_model_structure(
                model_name=model_name,
                source_model_path=model_path,
                triton_models_dir=triton_dir,
                metadata=metadata
            )
            configured.append(model_name)
            print()
        except Exception as e:
            print(f"Error configuring {model_path.name}: {e}")
            failed.append(model_path.name)
    
    # Summary
    print("=" * 50)
    print("Configuration Summary:")
    print(f"  Configured: {len(configured)}")
    print(f"  Failed: {len(failed)}")
    
    if failed:
        print("\nFailed models:")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)
    
    print("\nTriton model structure created successfully!")
    print(f"Models ready at: {triton_dir}")


if __name__ == "__main__":
    main()
