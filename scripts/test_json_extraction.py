#!/usr/bin/env python3
"""
Test JSON extraction with a cleaner prompt format.
"""

import httpx
import asyncio
import json
import re

TRITON_URL = "http://localhost:8000"
BLS_MODEL = "mistral_bls"

# JSON-focused prompt
EXTRACTION_PROMPT = """Extract key points from the text below that are relevant to the given context.
Return ONLY a JSON array of strings, nothing else.

Context: Military Logistics

Text: The military supply chain faced significant challenges. Logistics teams struggled with fuel distribution.

Output format: ["point 1", "point 2", ...]

JSON array:"""


async def test_json_extraction():
    """Test JSON extraction prompt."""
    payload = {
        "text_input": EXTRACTION_PROMPT,
        "parameters": {
            "max_tokens": 200,  # Shorter to avoid rambling
            "temperature": 0.3,  # Lower temp for more deterministic output
            "stream": False
        }
    }
    
    print("=" * 70)
    print("JSON EXTRACTION TEST")
    print("=" * 70)
    print(f"\nModel: {BLS_MODEL}")
    print(f"Prompt length: {len(EXTRACTION_PROMPT)} chars")
    print("\n" + "-" * 70)
    print("PROMPT:")
    print("-" * 70)
    print(EXTRACTION_PROMPT)
    print("\n" + "-" * 70)
    print("SENDING REQUEST...")
    print("-" * 70)
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(
                f"{TRITON_URL}/v2/models/{BLS_MODEL}/generate",
                json=payload
            )
            
            print(f"\nStatus: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                text_output = data.get("text_output", "")
                
                print(f"Response length: {len(text_output)} chars")
                print("\n" + "-" * 70)
                print("FULL RESPONSE:")
                print("-" * 70)
                print(text_output)
                print("\n" + "-" * 70)
                print("JSON PARSING ATTEMPT:")
                print("-" * 70)
                
                # Try to extract JSON array from response
                # Look for [...] pattern
                json_match = re.search(r'\[.*?\]', text_output, re.DOTALL)
                if json_match:
                    try:
                        parsed = json.loads(json_match.group())
                        print(f"✅ Successfully parsed JSON array with {len(parsed)} items:")
                        for i, item in enumerate(parsed):
                            print(f"  {i+1}. {item}")
                    except json.JSONDecodeError as e:
                        print(f"❌ JSON parse error: {e}")
                        print(f"   Matched text: {json_match.group()[:100]}...")
                else:
                    print("❌ No JSON array pattern found in response")
                        
            else:
                print(f"Error: {response.text}")
                
        except Exception as e:
            print(f"Request failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_json_extraction())
