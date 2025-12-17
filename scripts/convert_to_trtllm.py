#!/usr/bin/env python3
"""
TensorRT-LLM Conversion Script for Hyper-Swap Inference Station

Converts HuggingFace models to TensorRT-LLM engines for faster inference
and significantly reduced model swap times.

Requirements:
- tensorrt_llm package (pip install tensorrt-llm)
- NVIDIA GPU with sufficient VRAM
- Models already downloaded via download_models.sh
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

# Default configuration
DEFAULT_MODELS_DIR = os.path.expanduser("~/models")
DEFAULT_ENGINES_DIR = os.path.expanduser("~/models/trt_engines")

# Build configuration
DEFAULT_MAX_BATCH_SIZE = 8
DEFAULT_MAX_INPUT_LEN = 2048
DEFAULT_MAX_OUTPUT_LEN = 512
DEFAULT_MAX_BEAM_WIDTH = 1
DEFAULT_DTYPE = "float16"  # or "bfloat16" for newer GPUs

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
    return {"name": "unknown", "compute_capability": "8.0", "memory_gb": 24}


def get_model_config(model_dir: Path) -> dict:
    """Read model configuration from config.json."""
    config_path = model_dir / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            return json.load(f)
    return {}


def detect_model_type(model_dir: Path) -> str:
    """Detect the model architecture type."""
    config = get_model_config(model_dir)
    arch = config.get("architectures", [""])[0].lower()
    
    if "llama" in arch:
        return "llama"
    elif "mistral" in arch:
        return "llama"  # Mistral uses llama architecture in TRT-LLM
    elif "gpt2" in arch:
        return "gpt2"
    elif "falcon" in arch:
        return "falcon"
    elif "mpt" in arch:
        return "mpt"
    else:
        # Default to llama for most modern models
        log_warn(f"Unknown architecture '{arch}', defaulting to llama")
        return "llama"


def convert_checkpoint(
    model_dir: Path,
    output_dir: Path,
    model_type: str,
    tp_size: int = 1,
    dtype: str = DEFAULT_DTYPE
) -> Path:
    """
    Convert HuggingFace checkpoint to TensorRT-LLM format.
    
    This is step 1: convert weights to TRT-LLM checkpoint format.
    """
    checkpoint_dir = output_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    log_info(f"Converting checkpoint: {model_dir.name}")
    log_info(f"Model type: {model_type}")
    log_info(f"Output: {checkpoint_dir}")
    
    # Use TensorRT-LLM's convert_checkpoint script
    cmd = [
        sys.executable, "-m", f"tensorrt_llm.commands.convert_checkpoint",
        "--model_dir", str(model_dir),
        "--output_dir", str(checkpoint_dir),
        "--dtype", dtype,
        "--tp_size", str(tp_size),
    ]
    
    log_info(f"Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        log_error(f"Checkpoint conversion failed:")
        log_error(result.stderr)
        raise RuntimeError("Checkpoint conversion failed")
    
    log_info("Checkpoint conversion complete")
    return checkpoint_dir


def build_engine(
    checkpoint_dir: Path,
    output_dir: Path,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    max_input_len: int = DEFAULT_MAX_INPUT_LEN,
    max_output_len: int = DEFAULT_MAX_OUTPUT_LEN,
    max_beam_width: int = DEFAULT_MAX_BEAM_WIDTH,
) -> Path:
    """
    Build TensorRT engine from checkpoint.
    
    This is step 2: compile the optimized TensorRT engine.
    """
    engine_dir = output_dir / "engine"
    engine_dir.mkdir(parents=True, exist_ok=True)
    
    log_info(f"Building TensorRT engine...")
    log_info(f"Max batch size: {max_batch_size}")
    log_info(f"Max input length: {max_input_len}")
    log_info(f"Max output length: {max_output_len}")
    
    cmd = [
        "trtllm-build",
        "--checkpoint_dir", str(checkpoint_dir),
        "--output_dir", str(engine_dir),
        "--max_batch_size", str(max_batch_size),
        "--max_input_len", str(max_input_len),
        "--max_output_len", str(max_output_len),
        "--max_beam_width", str(max_beam_width),
        "--gemm_plugin", "float16",
        "--gpt_attention_plugin", "float16",
        "--remove_input_padding", "enable",
        "--paged_kv_cache", "enable",
        "--context_fmha", "enable",
    ]
    
    log_info(f"Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        log_error(f"Engine build failed:")
        log_error(result.stderr)
        raise RuntimeError("Engine build failed")
    
    log_info("Engine build complete")
    return engine_dir


def create_triton_trtllm_config(
    model_name: str,
    engine_dir: Path,
    triton_dir: Path,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
) -> Path:
    """
    Create Triton model repository structure for TensorRT-LLM backend.
    
    TensorRT-LLM with Triton uses the tensorrtllm backend which requires:
    - config.pbtxt with tensorrtllm backend
    - Engine files in the model version directory
    """
    model_dir = triton_dir / model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy engine files to version directory
    import shutil
    for engine_file in engine_dir.glob("*"):
        dest = version_dir / engine_file.name
        if engine_file.is_file():
            shutil.copy2(engine_file, dest)
        elif engine_file.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(engine_file, dest)
    
    # Create config.pbtxt for tensorrtllm backend
    config_content = f'''name: "{model_name}"
backend: "tensorrtllm"
max_batch_size: {max_batch_size}

model_transaction_policy {{
  decoupled: True
}}

instance_group [
  {{
    count: 1
    kind: KIND_GPU
    gpus: [0]
  }}
]

input [
  {{
    name: "input_ids"
    data_type: TYPE_INT32
    dims: [-1]
  }},
  {{
    name: "input_lengths"
    data_type: TYPE_INT32
    dims: [1]
    reshape: {{ shape: [] }}
  }},
  {{
    name: "request_output_len"
    data_type: TYPE_INT32
    dims: [1]
    reshape: {{ shape: [] }}
  }},
  {{
    name: "end_id"
    data_type: TYPE_INT32
    dims: [1]
    reshape: {{ shape: [] }}
    optional: true
  }},
  {{
    name: "pad_id"
    data_type: TYPE_INT32
    dims: [1]
    reshape: {{ shape: [] }}
    optional: true
  }}
]

output [
  {{
    name: "output_ids"
    data_type: TYPE_INT32
    dims: [-1, -1]
  }},
  {{
    name: "sequence_length"
    data_type: TYPE_INT32
    dims: [-1]
  }}
]

parameters {{
  key: "gpt_model_type"
  value: {{
    string_value: "inflight_fused_batching"
  }}
}}

parameters {{
  key: "gpt_model_path"
  value: {{
    string_value: "/models/{model_name}/1"
  }}
}}

parameters {{
  key: "batch_scheduler_policy"
  value: {{
    string_value: "max_utilization"
  }}
}}

parameters {{
  key: "enable_chunked_context"
  value: {{
    string_value: "true"
  }}
}}
'''
    
    config_path = model_dir / "config.pbtxt"
    with open(config_path, "w") as f:
        f.write(config_content)
    
    log_info(f"Created Triton config: {config_path}")
    return model_dir


def convert_model(
    model_dir: Path,
    engines_dir: Path,
    triton_dir: Path,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    max_input_len: int = DEFAULT_MAX_INPUT_LEN,
    max_output_len: int = DEFAULT_MAX_OUTPUT_LEN,
    dtype: str = DEFAULT_DTYPE,
    tp_size: int = 1,
) -> bool:
    """Convert a single model to TensorRT-LLM format."""
    model_name = model_dir.name
    sanitized_name = model_name.replace("-", "_") + "_trt"
    output_dir = engines_dir / sanitized_name
    
    log_info(f"=" * 60)
    log_info(f"Converting model: {model_name}")
    log_info(f"Output name: {sanitized_name}")
    log_info(f"=" * 60)
    
    try:
        # Detect model type
        model_type = detect_model_type(model_dir)
        
        # Step 1: Convert checkpoint
        checkpoint_dir = convert_checkpoint(
            model_dir=model_dir,
            output_dir=output_dir,
            model_type=model_type,
            tp_size=tp_size,
            dtype=dtype,
        )
        
        # Step 2: Build engine
        engine_dir = build_engine(
            checkpoint_dir=checkpoint_dir,
            output_dir=output_dir,
            max_batch_size=max_batch_size,
            max_input_len=max_input_len,
            max_output_len=max_output_len,
        )
        
        # Step 3: Create Triton config
        create_triton_trtllm_config(
            model_name=sanitized_name,
            engine_dir=engine_dir,
            triton_dir=triton_dir,
            max_batch_size=max_batch_size,
        )
        
        log_info(f"Successfully converted: {model_name} -> {sanitized_name}")
        return True
        
    except Exception as e:
        log_error(f"Failed to convert {model_name}: {e}")
        return False


def discover_models(models_dir: Path) -> list[Path]:
    """Discover HuggingFace models in the models directory."""
    models = []
    
    if not models_dir.exists():
        return models
    
    for item in models_dir.iterdir():
        if item.is_dir():
            # Check for safetensors or pytorch model files
            has_safetensors = list(item.glob("*.safetensors"))
            has_pytorch = list(item.glob("*.bin"))
            has_config = (item / "config.json").exists()
            
            if has_config and (has_safetensors or has_pytorch):
                # Skip already converted TRT models
                if not item.name.endswith("_trt") and "trt_engines" not in str(item):
                    models.append(item)
    
    return models


def main():
    parser = argparse.ArgumentParser(
        description="Convert HuggingFace models to TensorRT-LLM engines"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=DEFAULT_MODELS_DIR,
        help=f"Directory containing HuggingFace models (default: {DEFAULT_MODELS_DIR})"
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
        help="Specific model to convert (default: all discovered models)"
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=DEFAULT_MAX_BATCH_SIZE,
        help=f"Maximum batch size (default: {DEFAULT_MAX_BATCH_SIZE})"
    )
    parser.add_argument(
        "--max-input-len",
        type=int,
        default=DEFAULT_MAX_INPUT_LEN,
        help=f"Maximum input length (default: {DEFAULT_MAX_INPUT_LEN})"
    )
    parser.add_argument(
        "--max-output-len",
        type=int,
        default=DEFAULT_MAX_OUTPUT_LEN,
        help=f"Maximum output length (default: {DEFAULT_MAX_OUTPUT_LEN})"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=DEFAULT_DTYPE,
        choices=["float16", "bfloat16", "float32"],
        help=f"Data type for engine (default: {DEFAULT_DTYPE})"
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallelism size (default: 1, single GPU)"
    )
    
    args = parser.parse_args()
    
    models_dir = Path(args.models_dir)
    engines_dir = Path(args.engines_dir)
    triton_dir = Path(args.triton_dir) if args.triton_dir else models_dir
    
    # Get GPU info
    gpu_info = get_gpu_info()
    
    print(f"TensorRT-LLM Conversion Script")
    print(f"=" * 60)
    print(f"GPU: {gpu_info['name']} ({gpu_info['memory_gb']}GB)")
    print(f"Models directory: {models_dir}")
    print(f"Engines directory: {engines_dir}")
    print(f"Triton directory: {triton_dir}")
    print(f"Data type: {args.dtype}")
    print(f"Max batch size: {args.max_batch_size}")
    print(f"Max input length: {args.max_input_len}")
    print(f"Max output length: {args.max_output_len}")
    print()
    
    # Discover or select models
    if args.model:
        model_path = models_dir / args.model
        if not model_path.exists():
            log_error(f"Model not found: {model_path}")
            sys.exit(1)
        models = [model_path]
    else:
        models = discover_models(models_dir)
    
    if not models:
        log_error("No models found to convert.")
        log_error("Run download_models.sh first to download models.")
        sys.exit(1)
    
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
            model_dir=model_path,
            engines_dir=engines_dir,
            triton_dir=triton_dir,
            max_batch_size=args.max_batch_size,
            max_input_len=args.max_input_len,
            max_output_len=args.max_output_len,
            dtype=args.dtype,
            tp_size=args.tp_size,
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
            trt_name = name.replace("-", "_") + "_trt"
            print(f"  - {name} -> {trt_name}")
    
    if failed:
        print("\nFailed models:")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)
    
    print("\nTensorRT-LLM engines created successfully!")
    print(f"Engines stored at: {engines_dir}")
    print("\nTo use with Triton, update start_triton.sh to use the tensorrtllm image:")
    print("  TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.01-trtllm-python-py3")


if __name__ == "__main__":
    main()
