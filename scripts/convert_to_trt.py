#!/usr/bin/env python3
"""
TensorRT Conversion Script for Hyper-Swap Inference Station

Converts PyTorch/ONNX models to TensorRT engines for fast inference.
This is for NON-LLM models (vision, embedding, classification, etc.)

For LLM models, use convert_to_trtllm.py instead.

Workflow:
1. Export PyTorch model to ONNX (if not already ONNX)
2. Convert ONNX to TensorRT engine using trtexec
3. Create Triton config.pbtxt for tensorrt backend

Requirements:
- Run inside nvcr.io/nvidia/tensorrt container for conversion
- Or have tensorrt package installed locally
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

# Default configuration
DEFAULT_MODELS_DIR = os.path.expanduser("~/models")
DEFAULT_ENGINES_DIR = os.path.expanduser("~/models/trt_engines")

# Colors for output
RED = '\033[0;31m'
GREEN = '\033[0;32m'
YELLOW = '\033[1;33m'
NC = '\033[0m'


def log_info(msg: str):
    print(f"{GREEN}[INFO]{NC} {msg}")


def log_warn(msg: str):
    print(f"{YELLOW}[WARN]{NC} {msg}")


def log_error(msg: str):
    print(f"{RED}[ERROR]{NC} {msg}")


def get_gpu_info() -> dict:
    """Get GPU information for engine optimization."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
        lines = result.stdout.strip().split('\n')
        if lines:
            parts = lines[0].split(', ')
            return {
                "name": parts[0].strip(),
                "compute_capability": parts[1].strip(),
                "memory_gb": int(parts[2].strip()) // 1024
            }
    except Exception as e:
        log_warn(f"Could not get GPU info: {e}")
    return {"name": "unknown", "compute_capability": "8.9", "memory_gb": 24}


def check_trtexec() -> bool:
    """Check if trtexec is available."""
    try:
        result = subprocess.run(["trtexec", "--help"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def export_to_onnx(
    model_dir: Path,
    output_path: Path,
    model_type: str = "auto",
    opset_version: int = 17,
) -> Path:
    """
    Export a HuggingFace/PyTorch model to ONNX format.
    
    Args:
        model_dir: Path to the model directory
        output_path: Path for the output ONNX file
        model_type: Type of model (embedding, vision, classifier, auto)
        opset_version: ONNX opset version
        
    Returns:
        Path to the exported ONNX file
    """
    log_info(f"Exporting model to ONNX: {model_dir.name}")
    
    # Check if already ONNX
    existing_onnx = list(model_dir.glob("*.onnx"))
    if existing_onnx:
        log_info(f"Found existing ONNX file: {existing_onnx[0]}")
        shutil.copy(existing_onnx[0], output_path)
        return output_path
    
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer, AutoConfig
    except ImportError:
        log_error("torch and transformers required for ONNX export")
        log_error("Run: uv add torch transformers")
        raise
    
    config = AutoConfig.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, config=config)
    model.eval()
    
    # Determine input shape based on model type
    if model_type == "auto":
        arch = config.architectures[0].lower() if config.architectures else ""
        if "bert" in arch or "roberta" in arch or "distilbert" in arch:
            model_type = "embedding"
        elif "vit" in arch or "resnet" in arch or "convnext" in arch:
            model_type = "vision"
        else:
            model_type = "embedding"  # Default to embedding
    
    log_info(f"Detected model type: {model_type}")
    
    # Create dummy inputs based on model type
    if model_type == "embedding":
        batch_size = 1
        seq_length = 128
        dummy_input = {
            "input_ids": torch.ones(batch_size, seq_length, dtype=torch.long),
            "attention_mask": torch.ones(batch_size, seq_length, dtype=torch.long),
        }
        input_names = ["input_ids", "attention_mask"]
        output_names = ["last_hidden_state"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "sequence"},
            "attention_mask": {0: "batch_size", 1: "sequence"},
            "last_hidden_state": {0: "batch_size", 1: "sequence"},
        }
    elif model_type == "vision":
        batch_size = 1
        channels = 3
        height = 224
        width = 224
        dummy_input = torch.randn(batch_size, channels, height, width)
        input_names = ["pixel_values"]
        output_names = ["logits"]
        dynamic_axes = {
            "pixel_values": {0: "batch_size"},
            "logits": {0: "batch_size"},
        }
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Export to ONNX
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        if isinstance(dummy_input, dict):
            torch.onnx.export(
                model,
                tuple(dummy_input.values()),
                str(output_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                do_constant_folding=True,
            )
        else:
            torch.onnx.export(
                model,
                dummy_input,
                str(output_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                do_constant_folding=True,
            )
    
    log_info(f"ONNX export complete: {output_path}")
    return output_path


def convert_onnx_to_trt(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool = True,
    int8: bool = False,
    max_batch_size: int = 8,
    min_batch_size: int = 1,
    opt_batch_size: int = 4,
    max_workspace_gb: int = 4,
) -> Path:
    """
    Convert ONNX model to TensorRT engine using trtexec.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Output path for TRT engine
        fp16: Enable FP16 precision
        int8: Enable INT8 precision (requires calibration)
        max_batch_size: Maximum batch size
        min_batch_size: Minimum batch size
        opt_batch_size: Optimal batch size for tuning
        max_workspace_gb: Maximum workspace size in GB
        
    Returns:
        Path to the TRT engine
    """
    log_info(f"Converting ONNX to TensorRT: {onnx_path.name}")
    
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--memPoolSize=workspace:{max_workspace_gb}G",  # New syntax for TRT 10+
    ]
    
    if fp16:
        cmd.append("--fp16")
    if int8:
        cmd.append("--int8")
    
    # Add optimization profiles for dynamic shapes
    # This handles variable batch sizes
    cmd.extend([
        f"--minShapes=input_ids:{min_batch_size}x128,attention_mask:{min_batch_size}x128",
        f"--optShapes=input_ids:{opt_batch_size}x128,attention_mask:{opt_batch_size}x128",
        f"--maxShapes=input_ids:{max_batch_size}x128,attention_mask:{max_batch_size}x128",
    ])
    
    log_info(f"Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        log_error("trtexec failed:")
        log_error(result.stderr)
        # Try without dynamic shapes (simpler models)
        log_warn("Retrying without dynamic shape profiles...")
        cmd = [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            f"--memPoolSize=workspace:{max_workspace_gb}G",
        ]
        if fp16:
            cmd.append("--fp16")
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            log_error("trtexec failed again:")
            log_error(result.stderr)
            raise RuntimeError("TensorRT conversion failed")
    
    log_info(f"TensorRT engine created: {engine_path}")
    return engine_path


def create_triton_trt_config(
    model_name: str,
    engine_path: Path,
    triton_dir: Path,
    model_type: str = "embedding",
    max_batch_size: int = 8,
) -> Path:
    """
    Create Triton model repository structure for TensorRT backend.
    
    Args:
        model_name: Name for the Triton model
        engine_path: Path to the TRT engine file
        triton_dir: Triton model repository directory
        model_type: Type of model (embedding, vision)
        max_batch_size: Maximum batch size
        
    Returns:
        Path to the created model directory
    """
    model_dir = triton_dir / model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy engine to version directory
    dest_engine = version_dir / "model.plan"
    shutil.copy2(engine_path, dest_engine)
    
    # Generate config.pbtxt based on model type
    if model_type == "embedding":
        config_content = f'''name: "{model_name}"
backend: "tensorrt"
max_batch_size: {max_batch_size}

input [
  {{
    name: "input_ids"
    data_type: TYPE_INT64
    dims: [-1]
  }},
  {{
    name: "attention_mask"
    data_type: TYPE_INT64
    dims: [-1]
  }}
]

output [
  {{
    name: "last_hidden_state"
    data_type: TYPE_FP32
    dims: [-1, -1]
  }}
]

instance_group [
  {{
    count: 1
    kind: KIND_GPU
    gpus: [0]
  }}
]

dynamic_batching {{
  preferred_batch_size: [1, 2, 4, 8]
  max_queue_delay_microseconds: 100
}}
'''
    elif model_type == "vision":
        config_content = f'''name: "{model_name}"
backend: "tensorrt"
max_batch_size: {max_batch_size}

input [
  {{
    name: "pixel_values"
    data_type: TYPE_FP32
    dims: [3, 224, 224]
  }}
]

output [
  {{
    name: "logits"
    data_type: TYPE_FP32
    dims: [-1]
  }}
]

instance_group [
  {{
    count: 1
    kind: KIND_GPU
    gpus: [0]
  }}
]

dynamic_batching {{
  preferred_batch_size: [1, 2, 4, 8]
  max_queue_delay_microseconds: 100
}}
'''
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    config_path = model_dir / "config.pbtxt"
    with open(config_path, "w") as f:
        f.write(config_content)
    
    log_info(f"Created Triton config: {config_path}")
    return model_dir


def convert_model(
    model_path: Path,
    engines_dir: Path,
    triton_dir: Path,
    model_type: str = "auto",
    fp16: bool = True,
    max_batch_size: int = 8,
) -> bool:
    """Convert a single model to TensorRT format."""
    model_name = model_path.name
    sanitized_name = model_name.replace("-", "_").replace(".", "_") + "_trt"
    output_dir = engines_dir / sanitized_name
    
    log_info("=" * 60)
    log_info(f"Converting model: {model_name}")
    log_info(f"Output name: {sanitized_name}")
    log_info("=" * 60)
    
    try:
        # Step 1: Export to ONNX
        onnx_path = output_dir / "model.onnx"
        export_to_onnx(model_path, onnx_path, model_type=model_type)
        
        # Detect model type from export if auto
        if model_type == "auto":
            # Check config.json for architecture hints
            config_path = model_path / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                arch = config.get("architectures", [""])[0].lower()
                if "vit" in arch or "resnet" in arch or "convnext" in arch:
                    model_type = "vision"
                else:
                    model_type = "embedding"
            else:
                model_type = "embedding"
        
        # Step 2: Convert to TensorRT
        engine_path = output_dir / "model.plan"
        convert_onnx_to_trt(
            onnx_path=onnx_path,
            engine_path=engine_path,
            fp16=fp16,
            max_batch_size=max_batch_size,
        )
        
        # Step 3: Create Triton config
        create_triton_trt_config(
            model_name=sanitized_name,
            engine_path=engine_path,
            triton_dir=triton_dir,
            model_type=model_type,
            max_batch_size=max_batch_size,
        )
        
        log_info(f"Successfully converted: {model_name} -> {sanitized_name}")
        return True
        
    except Exception as e:
        log_error(f"Failed to convert {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def discover_non_llm_models(models_dir: Path) -> list[Path]:
    """
    Discover non-LLM models in the models directory.
    
    Looks for models that are NOT LLMs (no tokenizer.json with large vocab,
    or explicitly marked as embedding/vision models).
    """
    models = []
    
    if not models_dir.exists():
        return models
    
    for item in models_dir.iterdir():
        if not item.is_dir():
            continue
        
        # Skip already converted TRT models
        if item.name.endswith("_trt") or "trt_engines" in str(item):
            continue
        
        # Skip BLS models
        if item.name.endswith("_bls"):
            continue
        
        # Check for model files
        has_safetensors = list(item.glob("*.safetensors"))
        has_pytorch = list(item.glob("*.bin"))
        has_onnx = list(item.glob("*.onnx"))
        has_config = (item / "config.json").exists()
        
        if not (has_config and (has_safetensors or has_pytorch or has_onnx)):
            continue
        
        # Try to determine if it's an LLM or not
        config_path = item / "config.json"
        if config_path.exists():
            try:
                with open(config_path) as f:
                    config = json.load(f)
                arch = config.get("architectures", [""])[0].lower()
                
                # Skip LLM architectures (use convert_to_trtllm.py for these)
                llm_keywords = ["llama", "mistral", "gpt", "falcon", "mpt", "phi", "qwen", "gemma"]
                if any(kw in arch for kw in llm_keywords):
                    continue
                
                # Include embedding and vision models
                non_llm_keywords = ["bert", "roberta", "distilbert", "vit", "resnet", "convnext", "clip"]
                if any(kw in arch for kw in non_llm_keywords):
                    models.append(item)
                    continue
                
            except (json.JSONDecodeError, IOError):
                pass
        
        # Include ONNX files directly
        if has_onnx:
            models.append(item)
    
    return models


def main():
    parser = argparse.ArgumentParser(
        description="Convert non-LLM models to TensorRT engines"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=DEFAULT_MODELS_DIR,
        help=f"Directory containing models (default: {DEFAULT_MODELS_DIR})"
    )
    parser.add_argument(
        "--engines-dir",
        type=str,
        default=DEFAULT_ENGINES_DIR,
        help=f"Output directory for TRT engines (default: {DEFAULT_ENGINES_DIR})"
    )
    parser.add_argument(
        "--triton-dir",
        type=str,
        default=None,
        help="Triton model repository directory (default: same as models-dir)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Specific model to convert (default: all discovered non-LLM models)"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="auto",
        choices=["auto", "embedding", "vision"],
        help="Model type (default: auto-detect)"
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Enable FP16 precision (default: True)"
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 precision"
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=8,
        help="Maximum batch size (default: 8)"
    )
    
    args = parser.parse_args()
    
    models_dir = Path(args.models_dir)
    engines_dir = Path(args.engines_dir)
    triton_dir = Path(args.triton_dir) if args.triton_dir else models_dir
    fp16 = not args.no_fp16
    
    # Check for trtexec
    if not check_trtexec():
        log_error("trtexec not found!")
        log_error("Run this script inside the TensorRT container:")
        log_error("  ./scripts/convert_in_trt_container.sh")
        sys.exit(1)
    
    # Get GPU info
    gpu_info = get_gpu_info()
    
    print(f"TensorRT Conversion Script (Non-LLM Models)")
    print("=" * 60)
    print(f"GPU: {gpu_info['name']} ({gpu_info['memory_gb']}GB)")
    print(f"Models directory: {models_dir}")
    print(f"Engines directory: {engines_dir}")
    print(f"Triton directory: {triton_dir}")
    print(f"FP16: {fp16}")
    print(f"Max batch size: {args.max_batch_size}")
    print()
    
    # Discover or select models
    if args.model:
        model_path = models_dir / args.model
        if not model_path.exists():
            log_error(f"Model not found: {model_path}")
            sys.exit(1)
        models = [model_path]
    else:
        models = discover_non_llm_models(models_dir)
    
    if not models:
        log_warn("No non-LLM models found to convert.")
        log_info("This script is for embedding/vision models.")
        log_info("For LLM models, use convert_to_trtllm.py instead.")
        sys.exit(0)
    
    print(f"Found {len(models)} model(s) to convert:")
    for model in models:
        print(f"  - {model.name}")
    print()
    
    # Convert models
    engines_dir.mkdir(parents=True, exist_ok=True)
    
    converted = []
    failed = []
    
    for model_path in models:
        success = convert_model(
            model_path=model_path,
            engines_dir=engines_dir,
            triton_dir=triton_dir,
            model_type=args.model_type,
            fp16=fp16,
            max_batch_size=args.max_batch_size,
        )
        
        if success:
            converted.append(model_path.name)
        else:
            failed.append(model_path.name)
    
    # Summary
    print()
    print("=" * 60)
    print("Conversion Summary:")
    print(f"  Converted: {len(converted)}")
    print(f"  Failed: {len(failed)}")
    
    if converted:
        print("\nConverted models (use these names with Triton):")
        for name in converted:
            trt_name = name.replace("-", "_").replace(".", "_") + "_trt"
            print(f"  - {name} -> {trt_name}")
    
    if failed:
        print("\nFailed models:")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)
    
    print("\nTensorRT engines created successfully!")
    print(f"Engines stored at: {engines_dir}")
    print("\nThese models will work with your existing Triton setup.")
    print("Load them using the same API as TRT-LLM models.")


if __name__ == "__main__":
    main()
