"""
Triton Configuration Generator for Hyper-Swap Inference Station

Provides functions to generate Triton Inference Server configuration files
for vLLM models. Creates the required directory structure and config.pbtxt
files with proper settings for explicit model control mode.

Requirements: 2.7
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModelMetadata:
    """Metadata extracted from a model's config.json."""
    name: str
    max_model_len: int = 4096
    dtype: str = "auto"
    
    
@dataclass
class TritonConfig:
    """Triton model configuration."""
    name: str
    backend: str = "vllm"
    max_batch_size: int = 1
    model_transaction_policy: dict = field(default_factory=lambda: {"decoupled": True})
    instance_group: list = field(default_factory=lambda: [{"count": 1, "kind": "KIND_GPU", "gpus": [0]}])
    parameters: dict = field(default_factory=dict)


def extract_model_metadata(model_dir: Path) -> ModelMetadata:
    """
    Extract model metadata from config.json if available.
    
    Args:
        model_dir: Path to the model directory
        
    Returns:
        ModelMetadata with extracted or default values
    """
    metadata = ModelMetadata(name=model_dir.name)
    config_path = model_dir / "config.json"
    
    if config_path.exists():
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
                if "max_position_embeddings" in config:
                    metadata.max_model_len = config["max_position_embeddings"]
                if "torch_dtype" in config:
                    metadata.dtype = config["torch_dtype"]
        except (json.JSONDecodeError, IOError):
            pass  # Use defaults on error
    
    return metadata


def sanitize_model_name(name: str) -> str:
    """
    Sanitize model name for Triton compatibility.
    
    Triton model names should be alphanumeric with underscores.
    
    Args:
        name: Original model directory name
        
    Returns:
        Sanitized model name
    """
    sanitized = name.replace("-", "_")
    sanitized = "".join(c if c.isalnum() or c == "_" else "_" for c in sanitized)
    return sanitized


def generate_config_pbtxt(
    model_name: str,
    model_path: str,
    metadata: Optional[ModelMetadata] = None,
    gpu_memory_utilization: float = 0.90
) -> str:
    """
    Generate Triton config.pbtxt content for a vLLM model.
    
    The generated config includes:
    - backend: vllm
    - model_transaction_policy { decoupled: True } for explicit control mode
    - Single GPU instance configuration
    - vLLM-specific parameters
    
    Args:
        model_name: Name of the model for Triton
        model_path: Path to the model files
        metadata: Optional model metadata (uses defaults if None)
        gpu_memory_utilization: GPU memory fraction to use (default 0.90)
        
    Returns:
        String content for config.pbtxt
    """
    if metadata is None:
        metadata = ModelMetadata(name=model_name)
    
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
    string_value: "{metadata.dtype}"
  }}
}}

parameters {{
  key: "max_model_len"
  value: {{
    string_value: "{metadata.max_model_len}"
  }}
}}

parameters {{
  key: "gpu_memory_utilization"
  value: {{
    string_value: "{gpu_memory_utilization}"
  }}
}}

parameters {{
  key: "disable_log_requests"
  value: {{
    string_value: "true"
  }}
}}
'''
    return config


def create_triton_model_directory(
    model_name: str,
    source_model_path: Path,
    triton_models_dir: Path,
    metadata: Optional[ModelMetadata] = None
) -> Path:
    """
    Create Triton directory structure for a model.
    
    Creates the structure:
        /models/{name}/config.pbtxt
        /models/{name}/1/  (empty version directory)
    
    Args:
        model_name: Name for the Triton model (should be sanitized)
        source_model_path: Path to the source model files
        triton_models_dir: Base directory for Triton models
        metadata: Optional model metadata
        
    Returns:
        Path to the created model directory
    """
    model_dir = triton_models_dir / model_name
    version_dir = model_dir / "1"
    
    # Create directories
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate and write config.pbtxt
    config_content = generate_config_pbtxt(
        model_name=model_name,
        model_path=str(source_model_path),
        metadata=metadata
    )
    
    config_path = model_dir / "config.pbtxt"
    with open(config_path, "w") as f:
        f.write(config_content)
    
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
            safetensors = list(item.glob("*.safetensors"))
            if safetensors:
                models.append(item)
    
    return models


def validate_config_pbtxt(config_content: str) -> tuple[bool, list[str]]:
    """
    Validate that a config.pbtxt contains required fields.
    
    Checks for:
    - backend: "vllm"
    - model_transaction_policy { decoupled: True }
    - name field
    
    Args:
        config_content: The config.pbtxt content as string
        
    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []
    
    if 'backend: "vllm"' not in config_content:
        errors.append("Missing or incorrect backend specification (expected: vllm)")
    
    if "model_transaction_policy" not in config_content:
        errors.append("Missing model_transaction_policy")
    elif "decoupled: True" not in config_content:
        errors.append("model_transaction_policy must have decoupled: True")
    
    if 'name: "' not in config_content:
        errors.append("Missing name field")
    
    return len(errors) == 0, errors


# =============================================================================
# TensorRT Backend Configuration (for non-LLM models)
# =============================================================================

@dataclass
class TensorRTModelConfig:
    """Configuration for a TensorRT model."""
    name: str
    engine_path: str
    model_type: str = "embedding"  # embedding, vision, classifier
    max_batch_size: int = 8
    
    # Input/output specifications (auto-detected or manual)
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)


def generate_trt_config_pbtxt(
    model_name: str,
    model_type: str = "embedding",
    max_batch_size: int = 8,
) -> str:
    """
    Generate Triton config.pbtxt content for a TensorRT model.
    
    This is for non-LLM models using the standard tensorrt backend.
    For LLM models, use the tensorrtllm backend instead.
    
    Args:
        model_name: Name of the model for Triton
        model_type: Type of model (embedding, vision, classifier)
        max_batch_size: Maximum batch size
        
    Returns:
        String content for config.pbtxt
    """
    if model_type == "embedding":
        config = f'''name: "{model_name}"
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
        config = f'''name: "{model_name}"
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
    elif model_type == "classifier":
        config = f'''name: "{model_name}"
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
    
    return config


def create_trt_model_directory(
    model_name: str,
    engine_path: Path,
    triton_models_dir: Path,
    model_type: str = "embedding",
    max_batch_size: int = 8,
) -> Path:
    """
    Create Triton directory structure for a TensorRT model.
    
    Creates the structure:
        /models/{name}/config.pbtxt
        /models/{name}/1/model.plan
    
    Args:
        model_name: Name for the Triton model (should be sanitized)
        engine_path: Path to the TensorRT engine (.plan file)
        triton_models_dir: Base directory for Triton models
        model_type: Type of model (embedding, vision, classifier)
        max_batch_size: Maximum batch size
        
    Returns:
        Path to the created model directory
    """
    import shutil
    
    model_dir = triton_models_dir / model_name
    version_dir = model_dir / "1"
    
    # Create directories
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy engine file
    dest_engine = version_dir / "model.plan"
    shutil.copy2(engine_path, dest_engine)
    
    # Generate and write config.pbtxt
    config_content = generate_trt_config_pbtxt(
        model_name=model_name,
        model_type=model_type,
        max_batch_size=max_batch_size,
    )
    
    config_path = model_dir / "config.pbtxt"
    with open(config_path, "w") as f:
        f.write(config_content)
    
    return model_dir


def detect_model_backend(model_dir: Path) -> str:
    """
    Detect which backend a model should use.
    
    Returns:
        "tensorrtllm" for LLM models
        "tensorrt" for non-LLM models (embedding, vision)
        "vllm" for unoptimized HuggingFace models
    """
    # Check for TRT-LLM engine files
    if (model_dir / "1" / "rank0.engine").exists():
        return "tensorrtllm"
    
    # Check for TensorRT engine
    if (model_dir / "1" / "model.plan").exists():
        return "tensorrt"
    
    # Check config.json for architecture
    config_path = model_dir / "config.json"
    if config_path.exists():
        import json
        try:
            with open(config_path) as f:
                config = json.load(f)
            arch = config.get("architectures", [""])[0].lower()
            
            # LLM architectures
            llm_keywords = ["llama", "mistral", "gpt", "falcon", "mpt", "phi", "qwen", "gemma"]
            if any(kw in arch for kw in llm_keywords):
                return "vllm"  # Use vLLM for unoptimized LLMs
            
            # Non-LLM architectures
            return "vllm"  # Default to vLLM, can be converted to TRT
        except (json.JSONDecodeError, IOError):
            pass
    
    return "vllm"  # Default
