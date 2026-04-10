#!/usr/bin/env python3
"""
Test script for Triplex BLS - Knowledge Graph Extraction
"""

import httpx
import asyncio
import json

TRITON_URL = "http://localhost:8000"
BLS_MODEL = "triplex_bls"
TRT_MODEL = "triplex_trt"


async def load_models():
    """Load the Triplex models into Triton."""
    async with httpx.AsyncClient(timeout=120.0) as client:
        print("Loading triplex_trt...")
        r1 = await client.post(f"{TRITON_URL}/v2/repository/models/{TRT_MODEL}/load")
        print(f"  Status: {r1.status_code}")
        
        print("Loading triplex_bls...")
        r2 = await client.post(f"{TRITON_URL}/v2/repository/models/{BLS_MODEL}/load")
        print(f"  Status: {r2.status_code}")
        
        # Wait for models to be ready
        print("Waiting for models to be ready...")
        await asyncio.sleep(5)


def format_triplex_prompt(text: str, entities: list, predicates: list) -> str:
    """Format input in Triplex expected format."""
    ontology = {
        "entities": entities,
        "predicates": predicates
    }
    return f"""<|user|>
Given the following ontology, extract entities and triplets from the text.
Ontology:
{json.dumps(ontology)}
Text:
{text}
<|end|>
<|assistant|>"""


async def test_basic_extraction():
    """Test basic knowledge graph extraction."""
    print("\n" + "=" * 60)
    print("TEST 1: Basic Entity/Relationship Extraction")
    print("=" * 60)
    
    text = "John Smith is the CEO of Acme Corp. Acme Corp was founded in 2020 in San Francisco."
    prompt = format_triplex_prompt(
        text,
        entities=["Person", "Organization", "Location", "Date"],
        predicates=["founded_by", "ceo_of", "founded_in", "based_in"]
    )
    
    payload = {
        "text_input": prompt,
        "max_tokens": 512
    }
    
    print(f"Input text: {text}")
    print()
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{TRITON_URL}/v2/models/{BLS_MODEL}/generate",
            json=payload
        )
        
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("\nRaw Response:")
            print(json.dumps(data, indent=2))
            
            if "text_output" in data:
                try:
                    parsed = json.loads(data["text_output"])
                    print("\nParsed Output:")
                    print(f"  Entities: {json.dumps(parsed.get('entities', []), indent=4)}")
                    print(f"  Triplets: {json.dumps(parsed.get('triplets', []), indent=4)}")
                    if parsed.get('raw'):
                        print(f"  Raw items: {parsed.get('raw')}")
                except json.JSONDecodeError:
                    print(f"  text_output (raw): {data['text_output']}")
        else:
            print(f"Error: {response.text}")


async def test_scientist():
    """Test extraction with scientist example."""
    print("\n" + "=" * 60)
    print("TEST 2: Scientist Example")
    print("=" * 60)
    
    text = "Marie Curie discovered radium in 1898 at the University of Paris."
    prompt = format_triplex_prompt(
        text,
        entities=["Person", "Element", "Date", "Organization"],
        predicates=["discovered", "worked_at", "discovered_in"]
    )
    
    payload = {
        "text_input": prompt,
        "max_tokens": 512
    }
    
    print(f"Input text: {text}")
    print()
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{TRITON_URL}/v2/models/{BLS_MODEL}/generate",
            json=payload
        )
        
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("\nResponse:")
            print(json.dumps(data, indent=2))
        else:
            print(f"Error: {response.text}")


async def test_complex_text():
    """Test with more complex text."""
    print("\n" + "=" * 60)
    print("TEST 3: Complex Text Extraction")
    print("=" * 60)
    
    text = "Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. Tim Cook became CEO in 2011 after Jobs resigned. Apple is headquartered in Cupertino, California."
    prompt = format_triplex_prompt(
        text,
        entities=["Person", "Organization", "Location", "Date"],
        predicates=["founded_by", "ceo_of", "headquartered_in", "founded_in"]
    )
    
    payload = {
        "text_input": prompt,
        "max_tokens": 1024
    }
    
    print(f"Input text: {text[:80]}...")
    print()
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{TRITON_URL}/v2/models/{BLS_MODEL}/generate",
            json=payload
        )
        
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("\nResponse:")
            print(json.dumps(data, indent=2))
        else:
            print(f"Error: {response.text}")


async def main():
    print("Triplex BLS Test Suite")
    print("=" * 60)
    
    # Load models first
    await load_models()
    
    # Run tests
    await test_basic_extraction()
    await test_scientist()
    await test_complex_text()
    
    print("\n" + "=" * 60)
    print("Tests complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
