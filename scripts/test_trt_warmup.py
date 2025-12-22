#!/usr/bin/env python3
"""
Test script to figure out how to warm up TRT-LLM models.

TRT-LLM models in Triton use decoupled mode and don't support the standard /infer endpoint.
This script tests different approaches to verify a TRT model is ready.
"""

import httpx
import asyncio
import sys

TRITON_URL = "http://localhost:8000"
TRT_MODEL = "Llama_3_1_8B_Instruct_trt"
BLS_MODEL = "llama_bls"


async def test_model_ready(model_name: str) -> dict:
    """Check if model is ready via Triton API."""
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{TRITON_URL}/v2/models/{model_name}/ready")
            return {"endpoint": "ready", "status": response.status_code, "text": response.text}
        except Exception as e:
            return {"endpoint": "ready", "error": str(e)}


async def test_model_config(model_name: str) -> dict:
    """Get model config."""
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{TRITON_URL}/v2/models/{model_name}/config")
            return {"endpoint": "config", "status": response.status_code, "data": response.json() if response.status_code == 200 else response.text}
        except Exception as e:
            return {"endpoint": "config", "error": str(e)}


async def test_model_metadata(model_name: str) -> dict:
    """Get model metadata."""
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{TRITON_URL}/v2/models/{model_name}")
            return {"endpoint": "metadata", "status": response.status_code, "data": response.json() if response.status_code == 200 else response.text}
        except Exception as e:
            return {"endpoint": "metadata", "error": str(e)}


async def test_infer_endpoint(model_name: str) -> dict:
    """Test standard infer endpoint."""
    payload = {
        "inputs": [
            {"name": "input_ids", "datatype": "INT32", "shape": [1, 1], "data": [1]},
            {"name": "input_lengths", "datatype": "INT32", "shape": [1, 1], "data": [1]},
            {"name": "request_output_len", "datatype": "INT32", "shape": [1, 1], "data": [1]}
        ]
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(f"{TRITON_URL}/v2/models/{model_name}/infer", json=payload)
            return {"endpoint": "infer", "status": response.status_code, "text": response.text[:500]}
        except Exception as e:
            return {"endpoint": "infer", "error": str(e)}


async def test_generate_endpoint(model_name: str) -> dict:
    """Test generate endpoint (used by BLS models)."""
    payload = {
        "text_input": "Hello",
        "parameters": {"max_tokens": 1, "temperature": 0.1}
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(f"{TRITON_URL}/v2/models/{model_name}/generate", json=payload)
            return {"endpoint": "generate", "status": response.status_code, "text": response.text[:500]}
        except Exception as e:
            return {"endpoint": "generate", "error": str(e)}


async def test_grpc_health() -> dict:
    """Test if we can use gRPC for health check."""
    # This would require tritonclient, just note it as an option
    return {"endpoint": "grpc", "note": "Would need tritonclient.grpc for this"}


async def load_model(model_name: str) -> dict:
    """Load a model."""
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(f"{TRITON_URL}/v2/repository/models/{model_name}/load")
            return {"action": "load", "status": response.status_code, "text": response.text}
        except Exception as e:
            return {"action": "load", "error": str(e)}


async def unload_model(model_name: str) -> dict:
    """Unload a model."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(f"{TRITON_URL}/v2/repository/models/{model_name}/unload")
            return {"action": "unload", "status": response.status_code, "text": response.text}
        except Exception as e:
            return {"action": "unload", "error": str(e)}


async def main():
    print("=" * 60)
    print("TRT-LLM Model Warmup Test")
    print("=" * 60)
    
    # Test TRT model
    print(f"\n--- Testing TRT Model: {TRT_MODEL} ---")
    
    print("\n1. Model Ready Check:")
    result = await test_model_ready(TRT_MODEL)
    print(f"   {result}")
    
    print("\n2. Model Metadata:")
    result = await test_model_metadata(TRT_MODEL)
    print(f"   Status: {result.get('status')}")
    if 'data' in result and isinstance(result['data'], dict):
        print(f"   Name: {result['data'].get('name')}")
        print(f"   State: {result['data'].get('state')}")
    
    print("\n3. Model Config:")
    result = await test_model_config(TRT_MODEL)
    print(f"   Status: {result.get('status')}")
    
    print("\n4. Infer Endpoint (standard):")
    result = await test_infer_endpoint(TRT_MODEL)
    print(f"   Status: {result.get('status')}")
    print(f"   Response: {result.get('text', result.get('error'))[:200]}")
    
    print("\n5. Generate Endpoint:")
    result = await test_generate_endpoint(TRT_MODEL)
    print(f"   Status: {result.get('status')}")
    print(f"   Response: {result.get('text', result.get('error'))[:200]}")
    
    # Test BLS model
    print(f"\n--- Testing BLS Model: {BLS_MODEL} ---")
    
    print("\n1. Model Ready Check:")
    result = await test_model_ready(BLS_MODEL)
    print(f"   {result}")
    
    print("\n2. Generate Endpoint:")
    result = await test_generate_endpoint(BLS_MODEL)
    print(f"   Status: {result.get('status')}")
    print(f"   Response: {result.get('text', result.get('error'))[:200]}")
    
    print("\n" + "=" * 60)
    print("CONCLUSION:")
    print("- TRT models don't support /infer or /generate directly")
    print("- They only work through BLS wrapper")
    print("- Warmup should check /ready endpoint or use BLS")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
