# Sample API Calls

## Server

Start the server (default port 8000):
```bash
uv run uvicorn hyper_swap_station.router:app --host 0.0.0.0 --port 8000
```

---

## 1. Submit a Job

```bash
curl -X POST http://localhost:8000/pipeline/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "document": "Machine learning is a subset of artificial intelligence that enables systems to learn from data. Neural networks are inspired by biological neurons. Deep learning uses multiple layers to extract features. Transformers revolutionized NLP with attention mechanisms.",
    "bridge": "artificial intelligence research",
    "extraction_models": ["mistral_bls"],
    "slm_models": ["mistral_bls"],
    "ranking_models": ["mistral_bls", "Qwen2_5_7B_Instruct_bls", "gemma_2_9b_it_bls", "Phi_3_small_8k_instruct_bls"],
    "vote_threshold": 3,
    "top_n": 20,
    "chunk_size": 2000,
    "chunk_overlap": 200
  }'
```

Response:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "message": "Job submitted successfully (batch mode)"
}
```

---

## 2. Check Job Status

```bash
curl http://localhost:8000/pipeline/jobs/{job_id}
```

Example:
```bash
curl http://localhost:8000/pipeline/jobs/550e8400-e29b-41d4-a716-446655440000
```

Response:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "phase": "extraction",
  "progress": 0.5,
  "partial_results": ["tag 1", "tag 2"],
  "error": null
}
```

Phases: `pending` → `chunking` → `extraction` → `deduplication` → `ranking` → `complete`

---

## 3. Get Results (when complete)

```bash
curl http://localhost:8000/pipeline/jobs/{job_id}/results
```

Response:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "ranked_items": [
    {
      "content": "machine learning algorithms",
      "rank": 1,
      "relevance_score": 0.75,
      "original_index": 5,
      "source_model": "mistral_bls",
      "source_chunk": 0,
      "vote_count": 3,
      "voted_by": ["mistral_bls", "Qwen2_5_7B_Instruct_bls", "gemma_2_9b_it_bls"]
    }
  ],
  "stats": {
    "total_chunks": 1,
    "extraction_time_s": 2.5,
    "dedup_time_s": 1.2,
    "ranking_time_s": 3.1,
    "models_used": ["mistral_bls", "Qwen2_5_7B_Instruct_bls"],
    "swaps_performed": 0,
    "tasks_submitted": 6
  }
}
```

---

## 4. Check Queue Stats

```bash
curl http://localhost:8000/pipeline/queue/stats
```

Response:
```json
{
  "queue_depth": 12,
  "queue_by_model": {"mistral_bls": 5, "Qwen2_5_7B_Instruct_bls": 7},
  "models_with_tasks": ["mistral_bls", "Qwen2_5_7B_Instruct_bls"],
  "batch_mode_enabled": true
}
```

---

## Minimal Example (just required fields)

```bash
curl -X POST http://localhost:8000/pipeline/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "document": "Your document text here...",
    "bridge": "topic or context for filtering"
  }'
```

---

## Request Fields

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `document` | Yes | - | The text to process |
| `bridge` | Yes | - | Context/topic for relevance filtering |
| `extraction_models` | No | `["mistral_bls"]` | Models for initial extraction |
| `slm_models` | No | `["mistral_bls"]` | Models for deduplication voting |
| `ranking_models` | No | `["mistral_bls", ...]` | Models for priority voting |
| `vote_threshold` | No | `3` | Min votes needed (1-10) |
| `top_n` | No | `20` | Max results to return (1-100) |
| `chunk_size` | No | `2000` | Characters per chunk (100-10000) |
| `chunk_overlap` | No | `200` | Overlap between chunks (0-1000) |
