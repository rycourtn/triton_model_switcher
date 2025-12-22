# Current Problem: LLM Response Format Not Matching Parser

## STATUS: IN PROGRESS 🔄

## The Issue

The TRT-LLM model loading is now **FIXED** ✅. Models load correctly and inference succeeds.

However, the extraction pipeline is failing because:
1. Models return text (3381 chars from llama, 2647 chars from mistral)
2. The `parse_extraction_response()` method expects bullet points (`- point` or `* point`)
3. The LLM responses don't contain properly formatted bullet points
4. Result: 0 points extracted → "No master list available for deduplication"

## Evidence from Logs

```
Inference completed for model 'llama_bls': 502 tokens in 5.30s
Got response from 'llama_bls': 3381 chars
Extracted 0 points from chunk 0 using model 'llama_bls'
```

The model IS generating text, but the text doesn't match the expected bullet point format.

## Root Cause

The extraction prompt asks for bullet points:
```
Return your response as a bulleted list, with each point on its own line starting with "- ".
```

But the LLM may be:
1. Returning prose instead of bullet points
2. Using different formatting (e.g., `1.`, `a)`, or no bullets)
3. Including the prompt in the response (echo)
4. Generating irrelevant content

## Potential Solutions

### Option A: Use Grammar/Constrained Decoding (Recommended)
- TRT-LLM supports guided decoding with JSON schemas
- Force the model to output in a specific JSON format
- Requires updating BLS model config and parsing logic

### Option B: Improve Response Parsing
- Make the parser more flexible
- Accept more formats (numbered lists, prose sentences)
- Use regex to extract any sentence-like content

### Option C: Improve Prompt Engineering
- Add few-shot examples to the prompt
- Be more explicit about format requirements
- Add format validation instructions

## Next Steps

See `current_plan.md` for the implementation plan.

---

## Previous Issues (RESOLVED)

### TRT-LLM Model Loading ✅
- BLS models now correctly load their TRT dependencies first
- Warmup verification ensures TRT model is ready before BLS loads
- Model swapping works correctly with proper VRAM management
