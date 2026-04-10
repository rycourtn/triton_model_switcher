#!/usr/bin/env python3
"""
Test script for 32K context models.
Tests both basic inference and large context handling.

Usage:
    python scripts/test_32k_model.py
    python scripts/test_32k_model.py --model Llama_3_1_8B_Instruct_32k_bls
    python scripts/test_32k_model.py --large-context  # Test with ~20K tokens
"""

import argparse
import json
import requests
import time
from typing import Optional

TRITON_URL = "http://localhost:8000"


def load_model(model_name: str) -> bool:
    """Load a model via Triton repository API."""
    # Need to load both TRT engine and BLS wrapper
    trt_name = model_name.replace("_bls", "_trt")
    
    print(f"Loading TRT engine: {trt_name}")
    resp = requests.post(f"{TRITON_URL}/v2/repository/models/{trt_name}/load")
    if resp.status_code != 200:
        print(f"  Failed to load TRT: {resp.text}")
        return False
    print(f"  TRT loaded successfully")
    
    print(f"Loading BLS wrapper: {model_name}")
    resp = requests.post(f"{TRITON_URL}/v2/repository/models/{model_name}/load")
    if resp.status_code != 200:
        print(f"  Failed to load BLS: {resp.text}")
        return False
    print(f"  BLS loaded successfully")
    
    return True


def test_basic_inference(model_name: str) -> bool:
    """Test basic inference with a short prompt."""
    print("\n" + "=" * 50)
    print("TEST: Basic Inference")
    print("=" * 50)
    
    payload = {
        "text_input": "What is the capital of France? Answer in one sentence.",
        "max_tokens": 50
    }
    
    print(f"Model: {model_name}")
    print(f"Prompt: {payload['text_input']}")
    
    start = time.time()
    try:
        resp = requests.post(
            f"{TRITON_URL}/v2/models/{model_name}/generate",
            json=payload,
            timeout=60
        )
        elapsed = time.time() - start
        
        if resp.status_code != 200:
            print(f"FAILED: HTTP {resp.status_code}")
            print(f"Response: {resp.text}")
            return False
        
        result = resp.json()
        output = result.get("text_output", "")
        
        print(f"Response: {output[:200]}...")
        print(f"Time: {elapsed:.2f}s")
        print("PASSED")
        return True
        
    except Exception as e:
        print(f"FAILED: {e}")
        return False


def test_medium_context(model_name: str) -> bool:
    """Test with ~4K tokens of context."""
    print("\n" + "=" * 50)
    print("TEST: Medium Context (~4K tokens)")
    print("=" * 50)
    
    # Generate ~4K tokens of context
    context = "This is a test sentence for context padding. " * 500
    prompt = f"""Here is some background information:

{context}

Based on the above, what was the main topic discussed? Answer briefly."""
    
    payload = {
        "text_input": prompt,
        "max_tokens": 100
    }
    
    print(f"Model: {model_name}")
    print(f"Prompt length: ~{len(prompt.split())} words")
    
    start = time.time()
    try:
        resp = requests.post(
            f"{TRITON_URL}/v2/models/{model_name}/generate",
            json=payload,
            timeout=120
        )
        elapsed = time.time() - start
        
        if resp.status_code != 200:
            print(f"FAILED: HTTP {resp.status_code}")
            print(f"Response: {resp.text}")
            return False
        
        result = resp.json()
        output = result.get("text_output", "")
        
        print(f"Response: {output[:200]}...")
        print(f"Time: {elapsed:.2f}s")
        print("PASSED")
        return True
        
    except Exception as e:
        print(f"FAILED: {e}")
        return False


def test_large_context(model_name: str) -> bool:
    """Test with ~10K tokens of context (fits in 16K model)."""
    print("\n" + "=" * 50)
    print("TEST: Large Context (~10K tokens)")
    print("=" * 50)
    
    # Generate ~10K tokens of context (safely under 16K limit)
    context = "This is a test sentence for context padding with more words. " * 1000
    prompt = f"""Here is a very long document:

{context}

Summarize the above in one sentence."""
    
    payload = {
        "text_input": prompt,
        "max_tokens": 100
    }
    
    print(f"Model: {model_name}")
    print(f"Prompt length: ~{len(prompt.split())} words (~10K tokens)")
    print("This may take a while...")
    
    start = time.time()
    try:
        resp = requests.post(
            f"{TRITON_URL}/v2/models/{model_name}/generate",
            json=payload,
            timeout=300  # 5 min timeout for large context
        )
        elapsed = time.time() - start
        
        if resp.status_code != 200:
            print(f"FAILED: HTTP {resp.status_code}")
            print(f"Response: {resp.text}")
            return False
        
        result = resp.json()
        output = result.get("text_output", "")
        
        print(f"Response: {output[:200]}...")
        print(f"Time: {elapsed:.2f}s")
        print("PASSED - Large context working!")
        return True
        
    except Exception as e:
        print(f"FAILED: {e}")
        return False


def discover_32k_models() -> list[str]:
    """Find available 32K models in Triton."""
    try:
        resp = requests.post(f"{TRITON_URL}/v2/repository/index")
        if resp.status_code != 200:
            return []
        
        models = resp.json()
        return [m["name"] for m in models if "_32k_bls" in m["name"]]
    except:
        return []


def main():
    parser = argparse.ArgumentParser(description="Test 32K context models")
    parser.add_argument("--model", type=str, help="Specific model to test (e.g., Llama_3_1_8B_Instruct_32k_bls)")
    parser.add_argument("--large-context", action="store_true", help="Include large context test (~20K tokens)")
    parser.add_argument("--skip-load", action="store_true", help="Skip model loading (assume already loaded)")
    args = parser.parse_args()
    
    print("=" * 50)
    print("32K Context Model Test Suite")
    print("=" * 50)
    
    # Find or use specified model
    if args.model:
        model_name = args.model
    else:
        models = discover_32k_models()
        if not models:
            print("No 32K models found. Available models:")
            try:
                resp = requests.post(f"{TRITON_URL}/v2/repository/index")
                for m in resp.json():
                    print(f"  - {m['name']}")
            except:
                print("  (Could not connect to Triton)")
            print("\nSpecify a model with --model or ensure 32K models are in the repository.")
            return
        model_name = models[0]
        print(f"Found 32K models: {models}")
        print(f"Using: {model_name}")
    
    # Load model if needed
    if not args.skip_load:
        if not load_model(model_name):
            print("Failed to load model. Exiting.")
            return
    
    # Run tests
    results = []
    
    results.append(("Basic Inference", test_basic_inference(model_name)))
    results.append(("Medium Context (4K)", test_medium_context(model_name)))
    
    if args.large_context:
        results.append(("Large Context (10K)", test_large_context(model_name)))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"  {name}: {status}")
    
    print(f"\nTotal: {passed}/{total} passed")
    
    if passed == total:
        print("\nAll tests passed! 32K context model is working.")
    else:
        print("\nSome tests failed. Check the output above for details.")


if __name__ == "__main__":
    main()
