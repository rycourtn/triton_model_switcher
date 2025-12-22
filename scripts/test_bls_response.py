#!/usr/bin/env python3
"""
Test script to see what the BLS model actually returns.
"""

import httpx
import asyncio
import json

TRITON_URL = "http://localhost:8000"
BLS_MODEL = "llama_bls"


async def test_generate():
    """Test the generate endpoint and print raw response."""
    payload = {
        "text_input": "Hello, how are you?",
        "parameters": {
            "max_tokens": 50,
            "temperature": 0.7,
            "stream": False
        }
    }
    
    print(f"Testing {BLS_MODEL} generate endpoint...")
    print(f"Payload: {json.dumps(payload, indent=2)}")
    print()
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(
                f"{TRITON_URL}/v2/models/{BLS_MODEL}/generate",
                json=payload
            )
            
            print(f"Status: {response.status_code}")
            print(f"Headers: {dict(response.headers)}")
            print()
            print("Raw Response:")
            print(response.text)
            print()
            
            if response.status_code == 200:
                try:
                    data = response.json()
                    print("Parsed JSON:")
                    print(json.dumps(data, indent=2))
                    print()
                    print("Keys in response:", list(data.keys()))
                    
                    # Check for text_output
                    if "text_output" in data:
                        print(f"\ntext_output: '{data['text_output']}'")
                    else:
                        print("\nNo 'text_output' key found!")
                        
                except json.JSONDecodeError as e:
                    print(f"Failed to parse JSON: {e}")
                    
        except Exception as e:
            print(f"Request failed: {e}")


async def test_infer():
    """Test the infer endpoint format."""
    payload = {
        "inputs": [
            {
                "name": "text_input",
                "datatype": "BYTES",
                "shape": [1],
                "data": ["Hello, how are you?"]
            },
            {
                "name": "max_tokens",
                "datatype": "INT32",
                "shape": [1],
                "data": [50]
            }
        ]
    }
    
    print(f"\nTesting {BLS_MODEL} infer endpoint...")
    print(f"Payload: {json.dumps(payload, indent=2)}")
    print()
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(
                f"{TRITON_URL}/v2/models/{BLS_MODEL}/infer",
                json=payload
            )
            
            print(f"Status: {response.status_code}")
            print()
            print("Raw Response:")
            print(response.text[:1000])
            
        except Exception as e:
            print(f"Request failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_generate())
