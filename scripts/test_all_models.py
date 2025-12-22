#!/usr/bin/env python3
"""
Test all BLS models to verify they work correctly.

This script tests each model by:
1. Unloading any currently loaded TRT model
2. Loading the target TRT model
3. Loading the BLS wrapper
4. Running a simple generation test
5. Verifying the response

Usage:
    uv run python scripts/test_all_models.py
"""

import requests
import time
import json
import sys

TRITON_URL = "http://localhost:8000"

# Model configurations: (bls_name, trt_name)
MODELS = [
    ("mistral_bls", "Mistral_7B_Instruct_v0_3_trt"),
    ("llama_bls", "Llama_3_1_8B_Instruct_trt"),
    ("Phi_3_small_8k_instruct_bls", "Phi_3_small_8k_instruct_trt"),
    ("Qwen2_5_7B_Instruct_bls", "Qwen2_5_7B_Instruct_trt"),
    ("gemma_2_9b_it_bls", "gemma_2_9b_it_trt"),
]

TEST_PROMPT = "What is 2 + 2? Answer in one word:"


def get_loaded_models():
    """Get list of currently loaded models."""
    resp = requests.post(f"{TRITON_URL}/v2/repository/index")
    models = resp.json()
    loaded = []
    for m in models:
        if m.get("state") == "READY":
            loaded.append(m["name"])
    return loaded


def unload_model(model_name: str) -> bool:
    """Unload a model from Triton."""
    try:
        resp = requests.post(f"{TRITON_URL}/v2/repository/models/{model_name}/unload")
        if resp.status_code == 200:
            print(f"  ✓ Unloaded {model_name}")
            return True
        else:
            print(f"  ✗ Failed to unload {model_name}: {resp.text}")
            return False
    except Exception as e:
        print(f"  ✗ Error unloading {model_name}: {e}")
        return False


def load_model(model_name: str) -> bool:
    """Load a model into Triton."""
    try:
        resp = requests.post(f"{TRITON_URL}/v2/repository/models/{model_name}/load")
        if resp.status_code == 200:
            print(f"  ✓ Loaded {model_name}")
            return True
        else:
            print(f"  ✗ Failed to load {model_name}: {resp.text}")
            return False
    except Exception as e:
        print(f"  ✗ Error loading {model_name}: {e}")
        return False


def wait_for_model_ready(model_name: str, timeout: int = 60) -> bool:
    """Wait for a model to be ready."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = requests.get(f"{TRITON_URL}/v2/models/{model_name}/ready")
            if resp.status_code == 200:
                return True
        except:
            pass
        time.sleep(1)
    return False


def test_generation(bls_name: str) -> tuple[bool, str]:
    """Test text generation with a BLS model."""
    try:
        resp = requests.post(
            f"{TRITON_URL}/v2/models/{bls_name}/generate",
            json={"text_input": TEST_PROMPT, "max_tokens": 20},
            timeout=60
        )
        if resp.status_code == 200:
            result = resp.json()
            output = result.get("text_output", "")
            return True, output
        else:
            return False, f"HTTP {resp.status_code}: {resp.text}"
    except Exception as e:
        return False, str(e)


def unload_all_trt_models():
    """Unload all TRT models to free VRAM."""
    loaded = get_loaded_models()
    trt_models = [m for m in loaded if "_trt" in m]
    bls_models = [m for m in loaded if "_bls" in m]
    
    # Unload BLS first, then TRT
    for m in bls_models:
        unload_model(m)
    for m in trt_models:
        unload_model(m)
    
    time.sleep(2)  # Give time for VRAM to free


def test_model(bls_name: str, trt_name: str) -> dict:
    """Test a single model end-to-end."""
    result = {
        "bls_name": bls_name,
        "trt_name": trt_name,
        "trt_load": False,
        "bls_load": False,
        "generation": False,
        "output": "",
        "error": None
    }
    
    print(f"\n{'='*60}")
    print(f"Testing: {bls_name}")
    print(f"{'='*60}")
    
    # Unload everything first
    print("Step 1: Unloading all models...")
    unload_all_trt_models()
    
    # Load TRT model
    print(f"Step 2: Loading TRT model ({trt_name})...")
    if not load_model(trt_name):
        result["error"] = f"Failed to load TRT model {trt_name}"
        return result
    
    # Wait for TRT to be ready
    print("Step 3: Waiting for TRT model to be ready...")
    if not wait_for_model_ready(trt_name, timeout=120):
        result["error"] = f"TRT model {trt_name} not ready after 120s"
        return result
    result["trt_load"] = True
    print(f"  ✓ TRT model ready")
    
    # Load BLS model
    print(f"Step 4: Loading BLS model ({bls_name})...")
    if not load_model(bls_name):
        result["error"] = f"Failed to load BLS model {bls_name}"
        return result
    
    # Wait for BLS to be ready
    print("Step 5: Waiting for BLS model to be ready...")
    if not wait_for_model_ready(bls_name, timeout=30):
        result["error"] = f"BLS model {bls_name} not ready after 30s"
        return result
    result["bls_load"] = True
    print(f"  ✓ BLS model ready")
    
    # Test generation
    print(f"Step 6: Testing generation...")
    success, output = test_generation(bls_name)
    if success:
        result["generation"] = True
        result["output"] = output[:200]  # Truncate long outputs
        print(f"  ✓ Generation successful")
        print(f"  Output: {output[:100]}...")
    else:
        result["error"] = f"Generation failed: {output}"
        print(f"  ✗ Generation failed: {output}")
    
    return result


def main():
    print("="*60)
    print("Model Test Suite")
    print("="*60)
    print(f"Triton URL: {TRITON_URL}")
    print(f"Test prompt: {TEST_PROMPT}")
    print(f"Models to test: {len(MODELS)}")
    
    # Check Triton is running
    try:
        resp = requests.get(f"{TRITON_URL}/v2/health/live")
        if resp.status_code != 200:
            print("ERROR: Triton server not responding")
            sys.exit(1)
    except Exception as e:
        print(f"ERROR: Cannot connect to Triton: {e}")
        sys.exit(1)
    
    print("\n✓ Triton server is running")
    
    # Test each model
    results = []
    for bls_name, trt_name in MODELS:
        result = test_model(bls_name, trt_name)
        results.append(result)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    passed = 0
    failed = 0
    
    for r in results:
        status = "✓ PASS" if r["generation"] else "✗ FAIL"
        print(f"{status}: {r['bls_name']}")
        if r["error"]:
            print(f"       Error: {r['error']}")
        if r["generation"]:
            passed += 1
        else:
            failed += 1
    
    print(f"\nTotal: {passed} passed, {failed} failed")
    
    # Save results to JSON
    with open("model_test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to model_test_results.json")
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
