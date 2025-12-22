# Plan Two Summary: Ensemble Document Pipeline

## Overview

The Ensemble Document Pipeline extends the Hyper-Swap Inference Station with multi-model document processing capabilities. It processes large documents through multiple LLMs to extract, deduplicate, and rank key points relevant to a user-defined "Bridge" context.

## New Modules Added

### Core Pipeline Components

| Module | Purpose |
|--------|---------|
| `src/hyper_swap_station/chunker.py` | Splits documents into configurable chunks with overlap |
| `src/hyper_swap_station/prompt_cache.py` | LRU cache for tokenized system prompts |
| `src/hyper_swap_station/preload.py` | RAM pre-loading via vmtouch for fast model swaps |
| `src/hyper_swap_station/pipeline_scheduler.py` | Per-model queue management with longest-queue-wins |
| `src/hyper_swap_station/lookahead.py` | Background pre-loading of predicted next model |
| `src/hyper_swap_station/ensemble_extractor.py` | Multi-model extraction with Bridge context |
| `src/hyper_swap_station/similarity_vote.py` | SLM-based deduplication with consensus voting |
| `src/hyper_swap_station/priority_vote.py` | Relevance ranking with Bridge context |
| `src/hyper_swap_station/pipeline_api.py` | REST API for job submission and status tracking |

### Updated Modules

| Module | Changes |
|--------|---------|
| `src/hyper_swap_station/router.py` | Integrated pipeline routes and admin endpoints |

## New API Endpoints

### Pipeline Endpoints

```
POST /pipeline/jobs              - Submit a document processing job
GET  /pipeline/jobs/{job_id}     - Get job status (phase, progress, partial results)
GET  /pipeline/jobs/{job_id}/results - Get final ranked results with provenance
```

### Admin Endpoints

```
GET  /admin/preload/status       - Check RAM pre-load status for all models
POST /admin/preload/{model}      - Trigger RAM pre-load for a specific model
GET  /admin/cache/stats          - Get prompt cache statistics
POST /admin/cache/clear          - Clear entire prompt cache
POST /admin/cache/invalidate/{model} - Invalidate cache entries for a model
```

## How to Test

### Run All Tests

```bash
uv run pytest tests/ -v
```

All 73 tests should pass.

### Test Individual Components

```bash
# Test error handling
uv run pytest tests/test_error_handler.py -v

# Test response formatting
uv run pytest tests/test_response_handler.py -v

# Test stats collection
uv run pytest tests/test_stats_collector.py -v

# Test integration scenarios
uv run pytest tests/test_integration.py -v
```

### Verify Module Imports

```bash
uv run python -c "
from src.hyper_swap_station.chunker import Chunker, Chunk
from src.hyper_swap_station.prompt_cache import SystemPromptCache
from src.hyper_swap_station.preload import PreLoadSystem
from src.hyper_swap_station.pipeline_scheduler import PipelineScheduler
from src.hyper_swap_station.lookahead import LookAheadLoader
from src.hyper_swap_station.ensemble_extractor import EnsembleExtractor
from src.hyper_swap_station.similarity_vote import SimilarityVoteSystem
from src.hyper_swap_station.priority_vote import PriorityVoteSystem
from src.hyper_swap_station.pipeline_api import PipelineJobManager
print('All modules imported successfully!')
"
```

### Test Pipeline API (with server running)

```bash
# Submit a job
curl -X POST http://localhost:8000/pipeline/jobs \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    "document": "Your document text here...",
    "bridge": "Military Logistics",
    "extraction_models": ["llama_bls", "mistral_bls"],
    "top_n": 10
  }'

# Check job status
curl http://localhost:8000/pipeline/jobs/{job_id} \
  -H "X-API-Key: your-api-key"

# Get results
curl http://localhost:8000/pipeline/jobs/{job_id}/results \
  -H "X-API-Key: your-api-key"
```

### Test Chunker Directly

```python
from src.hyper_swap_station.chunker import Chunker

chunker = Chunker(chunk_size=500, overlap=50)
chunks = chunker.chunk("Your long document text here...")
for chunk in chunks:
    print(f"Chunk {chunk.index}: {len(chunk.content)} chars")
```

## Pipeline Flow

1. **Chunking** - Document split into overlapping segments
2. **Extraction** - Each chunk processed by multiple models (convoy-style)
3. **Deduplication** - SLMs vote on duplicate pairs, consensus merges
4. **Ranking** - Final model ranks items by Bridge relevance

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 2000 | Characters per chunk |
| `chunk_overlap` | 200 | Overlap between chunks |
| `extraction_models` | `["llama_bls", "mistral_bls"]` | Models for extraction |
| `slm_models` | `["phi_bls"]` | Models for deduplication voting |
| `ranking_model` | `"llama_bls"` | Model for priority ranking |
| `top_n` | 20 | Number of top items to return |
| `consensus_threshold` | 2 | Votes needed to merge duplicates |

## Spec Documentation

Full requirements, design, and task list available at:
- `.kiro/specs/ensemble-document-pipeline/requirements.md`
- `.kiro/specs/ensemble-document-pipeline/design.md`
- `.kiro/specs/ensemble-document-pipeline/tasks.md`
