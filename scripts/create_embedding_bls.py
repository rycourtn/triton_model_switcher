#!/usr/bin/env python3
"""
Create a BLS (Business Logic Scripting) model for embedding text.

This creates a Triton ensemble that:
1. Accepts raw text input
2. Tokenizes using the model's tokenizer
3. Calls the TensorRT embedding model
4. Returns the embedding vector

Usage:
    python scripts/create_embedding_bls.py --model all_MiniLM_L6_v2_trt
"""

import argparse
import os
from pathlib import Path

MODELS_DIR = os.path.expanduser("~/models")


def create_tokenizer_model(model_name: str, tokenizer_name: str, models_dir: Path) -> Path:
    """Create a Python backend model for tokenization."""
    
    tokenizer_model_name = f"{model_name}_tokenizer"
    model_dir = models_dir / tokenizer_model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # config.pbtxt for tokenizer
    config = f'''name: "{tokenizer_model_name}"
backend: "python"
max_batch_size: 0

input [
  {{
    name: "text"
    data_type: TYPE_STRING
    dims: [-1]
  }}
]

output [
  {{
    name: "input_ids"
    data_type: TYPE_INT64
    dims: [-1, -1]
  }},
  {{
    name: "attention_mask"
    data_type: TYPE_INT64
    dims: [-1, -1]
  }}
]

instance_group [
  {{
    count: 1
    kind: KIND_CPU
  }}
]
'''
    
    (model_dir / "config.pbtxt").write_text(config)
    
    # Python model file
    model_py = f'''import json
import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer


class TritonPythonModel:
    """Tokenizer model for embedding pipeline."""
    
    def initialize(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained("{tokenizer_name}")
        self.max_length = 128
    
    def execute(self, requests):
        responses = []
        
        for request in requests:
            # Get input text
            text_tensor = pb_utils.get_input_tensor_by_name(request, "text")
            texts = [t.decode("utf-8") for t in text_tensor.as_numpy().flatten()]
            
            # Tokenize
            encoded = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="np"
            )
            
            input_ids = encoded["input_ids"].astype(np.int64)
            attention_mask = encoded["attention_mask"].astype(np.int64)
            
            # Create output tensors
            input_ids_tensor = pb_utils.Tensor("input_ids", input_ids)
            attention_mask_tensor = pb_utils.Tensor("attention_mask", attention_mask)
            
            response = pb_utils.InferenceResponse(
                output_tensors=[input_ids_tensor, attention_mask_tensor]
            )
            responses.append(response)
        
        return responses
    
    def finalize(self):
        pass
'''
    
    (version_dir / "model.py").write_text(model_py)
    
    print(f"Created tokenizer model: {tokenizer_model_name}")
    return model_dir


def create_bls_model(model_name: str, trt_model_name: str, models_dir: Path) -> Path:
    """Create the BLS ensemble model."""
    
    bls_model_name = f"{model_name}_bls"
    tokenizer_model_name = f"{model_name}_tokenizer"
    model_dir = models_dir / bls_model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # config.pbtxt for BLS
    config = f'''name: "{bls_model_name}"
backend: "python"
max_batch_size: 0

input [
  {{
    name: "text"
    data_type: TYPE_STRING
    dims: [-1]
  }}
]

output [
  {{
    name: "embedding"
    data_type: TYPE_FP32
    dims: [-1, 384]
  }}
]

instance_group [
  {{
    count: 1
    kind: KIND_CPU
  }}
]
'''
    
    (model_dir / "config.pbtxt").write_text(config)
    
    # Python BLS model
    model_py = f'''import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    """
    BLS model for text embedding.
    
    Pipeline:
    1. text -> tokenizer -> input_ids, attention_mask
    2. input_ids, attention_mask -> TRT model -> embeddings
    3. Mean pooling -> final embedding
    """
    
    def initialize(self, args):
        self.tokenizer_model = "{tokenizer_model_name}"
        self.trt_model = "{trt_model_name}"
    
    def execute(self, requests):
        responses = []
        
        for request in requests:
            # Get input text
            text_tensor = pb_utils.get_input_tensor_by_name(request, "text")
            
            # Step 1: Tokenize
            tokenizer_request = pb_utils.InferenceRequest(
                model_name=self.tokenizer_model,
                requested_output_names=["input_ids", "attention_mask"],
                inputs=[text_tensor]
            )
            tokenizer_response = tokenizer_request.exec()
            
            if tokenizer_response.has_error():
                error = pb_utils.TritonError(f"Tokenizer failed: {{tokenizer_response.error().message()}}")
                responses.append(pb_utils.InferenceResponse(error=error))
                continue
            
            input_ids = pb_utils.get_output_tensor_by_name(tokenizer_response, "input_ids")
            attention_mask = pb_utils.get_output_tensor_by_name(tokenizer_response, "attention_mask")
            
            # Step 2: Get embeddings from TRT model
            trt_request = pb_utils.InferenceRequest(
                model_name=self.trt_model,
                requested_output_names=["last_hidden_state"],
                inputs=[input_ids, attention_mask]
            )
            trt_response = trt_request.exec()
            
            if trt_response.has_error():
                error = pb_utils.TritonError(f"TRT model failed: {{trt_response.error().message()}}")
                responses.append(pb_utils.InferenceResponse(error=error))
                continue
            
            # Get hidden states
            hidden_states = pb_utils.get_output_tensor_by_name(
                trt_response, "last_hidden_state"
            ).as_numpy()
            
            # Step 3: Mean pooling
            mask = attention_mask.as_numpy()
            mask_expanded = np.expand_dims(mask, -1)
            sum_embeddings = np.sum(hidden_states * mask_expanded, axis=1)
            sum_mask = np.sum(mask_expanded, axis=1)
            embeddings = sum_embeddings / np.maximum(sum_mask, 1e-9)
            
            # Normalize (optional but common for sentence embeddings)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-9)
            
            embedding_tensor = pb_utils.Tensor("embedding", embeddings.astype(np.float32))
            responses.append(pb_utils.InferenceResponse(output_tensors=[embedding_tensor]))
        
        return responses
    
    def finalize(self):
        pass
'''
    
    (version_dir / "model.py").write_text(model_py)
    
    print(f"Created BLS model: {bls_model_name}")
    return model_dir


def main():
    parser = argparse.ArgumentParser(description="Create embedding BLS model")
    parser.add_argument("--model", default="all_MiniLM_L6_v2_trt", help="TRT model name")
    parser.add_argument("--tokenizer", default="sentence-transformers/all-MiniLM-L6-v2", 
                        help="HuggingFace tokenizer name")
    parser.add_argument("--models-dir", default=MODELS_DIR, help="Models directory")
    
    args = parser.parse_args()
    models_dir = Path(args.models_dir)
    
    # Extract base name (remove _trt suffix for naming)
    base_name = args.model.replace("_trt", "")
    
    print(f"Creating embedding BLS for {args.model}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Models dir: {models_dir}")
    print()
    
    # Create tokenizer model
    create_tokenizer_model(base_name, args.tokenizer, models_dir)
    
    # Create BLS model
    create_bls_model(base_name, args.model, models_dir)
    
    print()
    print("Done! Load the models with:")
    print(f"  curl -X POST http://localhost:8000/v2/repository/models/{base_name}_tokenizer/load")
    print(f"  curl -X POST http://localhost:8000/v2/repository/models/{base_name}_bls/load")
    print()
    print("Then embed text with:")
    print(f'  curl -X POST http://localhost:8000/v2/models/{base_name}_bls/infer \\')
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"inputs": [{"name": "text", "shape": [1], "datatype": "BYTES", "data": ["Hello world"]}]}\'')


if __name__ == "__main__":
    main()
