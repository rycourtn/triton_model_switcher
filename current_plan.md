# Current Plan: Fix LLM Response Parsing

## Goal
Get the extraction pipeline to successfully extract bullet points from LLM responses.

## Current Status
- FastAPI server needs to be started
- Need to diagnose what format the LLM actually returns

## To Test (Run These Commands)

### Step 1: Start Triton Server
```bash
./scripts/start_triton_trtllm.sh
```

### Step 2: Start FastAPI Server
```bash
uv run uvicorn src.hyper_swap_station.router:app --host 0.0.0.0 --port 9000
```

### Step 3: Run Extraction Test
```bash
uv run python scripts/test_extraction_response.py
```

This will show us exactly what format the LLM is returning.

---

## Diagnosis Steps (Do First)

### Step 1: See What the Model Actually Returns
Create a test script to call the model directly and print the full response.

```bash
uv run python scripts/test_extraction_response.py
```

This will show us exactly what format the LLM is returning.

### Step 2: Decide on Fix Approach
Based on the response format, choose one of:
- **If response has bullet points but wrong format**: Fix the parser regex
- **If response is prose**: Either improve prompt or use grammar constraints
- **If response is garbage**: Check prompt construction

---

## Implementation Options

### Option A: Grammar/Constrained Decoding (Best for Reliability)

TRT-LLM supports guided decoding. We can force JSON output:

1. Update BLS model config to enable guided decoding
2. Define a JSON schema for extraction output:
   ```json
   {
     "type": "object",
     "properties": {
       "points": {
         "type": "array",
         "items": {"type": "string"}
       }
     }
   }
   ```
3. Update parser to handle JSON response

**Pros**: Guaranteed format, no parsing failures
**Cons**: Requires model config changes, may affect generation quality

### Option B: Flexible Parser (Quick Fix)

Make `parse_extraction_response()` more flexible:

1. Try bullet point parsing first
2. Fall back to sentence extraction
3. Accept numbered lists, lettered lists, etc.

```python
# Try multiple formats
patterns = [
    r'^[-*•]\s*(.+)$',           # Bullet points
    r'^\d+[.)]\s*(.+)$',         # Numbered lists
    r'^[a-z][.)]\s*(.+)$',       # Lettered lists
    r'^(?:Key point|Point):\s*(.+)$',  # Labeled points
]
```

**Pros**: Quick to implement, no model changes
**Cons**: May extract noise, less reliable

### Option C: Better Prompt Engineering

Improve the extraction prompt:

1. Add few-shot examples showing exact format
2. Add explicit format instructions
3. Add "IMPORTANT: You MUST format as bullet points"

**Pros**: No code changes needed
**Cons**: LLMs may still ignore instructions

---

## Recommended Approach

**Phase 1 (Now)**: Diagnose with test script
**Phase 2 (Quick Win)**: Improve parser flexibility (Option B)
**Phase 3 (If needed)**: Add grammar constraints (Option A)

---

## Test Script to Create

```python
# scripts/test_extraction_response.py
# Calls the model with the extraction prompt and prints full response
```

## Files to Modify

1. `src/hyper_swap_station/ensemble_extractor.py`
   - Add logging to see full response
   - Improve `parse_extraction_response()` flexibility

2. `src/hyper_swap_station/ensemble_extractor.py` (prompt)
   - Consider adding few-shot examples

3. (Optional) BLS model config for grammar constraints

---

## Success Criteria

- [ ] Can see actual LLM response in logs
- [ ] Parser extracts at least some points from response
- [ ] Pipeline completes without "No master list" error
- [ ] Extracted points are relevant to the Bridge context
