#!/usr/bin/env python3
"""
Test script to see what the LLM actually returns for extraction prompts.
Tests the JSON array format that the ensemble extractor uses.
"""

import httpx
import asyncio
import json
import re

TRITON_URL = "http://localhost:8000"
BLS_MODEL = "mistral_bls"

# JSON format prompt matching EnsembleExtractor.DEFAULT_PROMPT_TEMPLATE
EXTRACTION_PROMPT = """Extract key points from the text below that are relevant to the given context.
Return ONLY a JSON array of strings, nothing else.

Context: Military Logistics

Text: The military supply chain faced significant challenges during the operation. Logistics teams struggled with fuel distribution across remote bases. Communication breakdowns led to delayed shipments. Weather conditions further complicated air transport of critical supplies.

Output format: ["point 1", "point 2", ...]

JSON array:"""


def parse_json_response(response: str, prompt: str = "") -> list[str]:
    """Parse JSON array from response, stripping echoed prompt if present."""
    # Strip echoed prompt
    if prompt and response.startswith(prompt):
        response = response[len(prompt):].strip()
        print(f"Stripped echoed prompt, remaining: {len(response)} chars")
    
    points = []
    seen = set()
    
    # Find JSON array using bracket matching
    bracket_start = response.find('[')
    if bracket_start != -1:
        depth = 0
        for i, char in enumerate(response[bracket_start:], bracket_start):
            if char == '[':
                depth += 1
            elif char == ']':
                depth -= 1
                if depth == 0:
                    json_str = response[bracket_start:i+1]
                    print(f"\nFound JSON array: {json_str[:200]}...")
                    try:
                        parsed = json.loads(json_str)
                        if isinstance(parsed, list):
                            for item in parsed:
                                if isinstance(item, str) and len(item.strip()) >= 5:
                                    point = item.strip()
                                    if point.lower() not in seen:
                                        seen.add(point.lower())
                                        points.append(point)
                        print(f"Successfully parsed {len(points)} points")
                        return points
                    except json.JSONDecodeError as e:
                        print(f"JSON parse error: {e}")
                    break
    
    return points


async def test_extraction():
    """Test the extraction prompt and print full response."""
    payload = {
        "text_input": EXTRACTION_PROMPT,
        "parameters": {
            "max_tokens": 500,
            "temperature": 0.3,  # Lower temp for more consistent JSON
            "stream": False
        }
    }
    
    print("=" * 70)
    print("EXTRACTION RESPONSE TEST (JSON FORMAT)")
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
                print("PARSING ANALYSIS:")
                print("-" * 70)
                
                # Try to parse with our function
                points = parse_json_response(text_output, EXTRACTION_PROMPT)
                
                if points:
                    print(f"\n✅ Successfully extracted {len(points)} points:")
                    for i, point in enumerate(points, 1):
                        print(f"  {i}. {point}")
                else:
                    print("\n❌ No points extracted!")
                    print("\nLooking for JSON arrays in response...")
                    
                    # Debug: show any [...] patterns found
                    arrays = re.findall(r'\[[^\]]*\]', text_output)
                    if arrays:
                        print(f"Found {len(arrays)} potential arrays:")
                        for arr in arrays[:3]:
                            print(f"  {arr[:100]}...")
                    else:
                        print("No [...] patterns found in response")
                        
            else:
                print(f"Error: {response.text}")
                
        except Exception as e:
            print(f"Request failed: {e}")


if __name__ == "__main__":
    asyncio.run(test_extraction())
