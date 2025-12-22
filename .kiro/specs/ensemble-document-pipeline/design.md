# Design Document: Ensemble Document Pipeline

## Overview

The Ensemble Document Pipeline is a multi-model document processing system that builds on the existing Hyper-Swap Inference Station infrastructure. It orchestrates multiple LLMs to extract, deduplicate, and rank key points from large documents, filtered by a user-defined "Bridge" context.

The system leverages the existing TRT-LLM + Triton infrastructure with ~4-6s model swaps, adding:
- Document chunking with configurable overlap
- Ensemble extraction across multiple models (convoy-style scheduling)
- SLM-based similarity voting for deduplication
- Priority ranking with Bridge context filtering
- Enhanced scheduler with per-model queues, RAM pre-loading, and look-ahead

## Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph "Document Pipeline"
        Doc[Document Input] --> Chunker[Chunker]
        Chunker --> ChunkQueue[Chunk Queue]
    end
    
    subgraph "Ensemble Extraction"
        ChunkQueue --> ModelA[Model A Queue<br/>e.g., Llama]
        ChunkQueue --> ModelB[Model B Queue<br/>e.g., Mistral]
        ModelA --> Scheduler
        ModelB --> Scheduler
        Scheduler --> Triton[Triton Server]
    end
    
    subgraph "Memory Management"
        RAM[RAM Cache<br/>vmtouch] --> PreLoad[Pre-Load System]
        PreLoad --> LookAhead[Look-Ahead Loader]
        LookAhead --> Scheduler
    end
    
    subgraph "Post-Processing"
        Triton --> Merger[Master List Merger]
        Merger --> SLMQueue[SLM Queue<br/>e.g., Phi-3]
        SLMQueue --> Scheduler
        Scheduler --> Dedup[Deduplication]
        Dedup --> RankQueue[Ranking Queue]
        RankQueue --> Scheduler
        Scheduler --> Ranker[Priority Ranker]
    end
    
    subgraph "Caching"
        PromptCache[System Prompt Cache]
        PromptCache --> Triton
    end
    
    Ranker --> Output[Ranked Results]
```

### Pipeline Flow

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Chunker
    participant Scheduler
    participant Triton
    participant Merger
    participant Dedup
    participant Ranker
    
    Client->>API: Submit document + Bridge
    API->>Chunker: Split document
    Chunker->>Scheduler: Queue chunks for Model A
    
    loop All chunks with Model A
        Scheduler->>Triton: Process batch
        Triton-->>Scheduler: Extracted points
    end
    
    Scheduler->>Scheduler: Swap to Model B
    
    loop All chunks with Model B
        Scheduler->>Triton: Process batch
        Triton-->>Scheduler: Extracted points
    end
    
    Scheduler->>Merger: Combine all results
    Merger->>Scheduler: Master List
    
    Scheduler->>Scheduler: Swap to SLM
    Scheduler->>Triton: Similarity vote
    Triton-->>Dedup: Duplicate pairs
    Dedup->>Scheduler: Deduplicated list
    
    Scheduler->>Scheduler: Swap to ranking model
    Scheduler->>Triton: Priority vote
    Triton-->>Ranker: Top N items
    Ranker->>API: Ranked results
    API->>Client: Final output
```

## Components and Interfaces

### 1. Document Chunker (`src/hyper_swap_station/chunker.py`)

**Purpose**: Split large documents into processable segments with overlap

**Interface**:
```python
class Chunker:
    def __init__(self, chunk_size: int = 2000, overlap: int = 200):
        ...
    
    def chunk(self, document: str) -> list[Chunk]:
        """Split document into chunks preserving paragraph boundaries."""
        ...

@dataclass
class Chunk:
    index: int
    content: str
    start_char: int
    end_char: int
```

**Key Features**:
- Configurable chunk size and overlap
- Paragraph boundary preservation
- Character position tracking for provenance

### 2. Ensemble Extractor (`src/hyper_swap_station/ensemble_extractor.py`)

**Purpose**: Coordinate multi-model extraction with Bridge context

**Interface**:
```python
class EnsembleExtractor:
    def __init__(self, models: list[str], bridge: str):
        ...
    
    async def extract(self, chunks: list[Chunk]) -> MasterList:
        """Run all chunks through all models, return combined results."""
        ...

@dataclass
class ExtractionResult:
    chunk_index: int
    model: str
    points: list[str]
    
@dataclass
class MasterList:
    items: list[MasterListItem]
    
@dataclass
class MasterListItem:
    index: int
    content: str
    source_model: str
    source_chunk: int
```

**Key Features**:
- Queues all chunks for each model sequentially
- Uses Bridge context in extraction prompts
- Tracks source attribution for all points

### 3. Enhanced Scheduler (`src/hyper_swap_station/pipeline_scheduler.py`)

**Purpose**: Per-model queue management with look-ahead pre-loading

**Interface**:
```python
class PipelineScheduler:
    def __init__(self, models: list[str], batch_size: int = 8):
        ...
    
    def enqueue(self, model: str, request: PipelineRequest) -> None:
        """Add request to model-specific queue."""
        ...
    
    async def run(self) -> None:
        """Main scheduler loop: pick winner, process batch, evaluate."""
        ...
    
    def get_winner(self) -> str | None:
        """Return model with longest queue, or None if all empty."""
        ...

@dataclass
class PipelineRequest:
    id: str
    model: str
    prompt: str
    callback: Callable[[str], None]
```

**Key Features**:
- Per-model queues (dict[str, asyncio.Queue])
- Longest-queue-wins selection
- Configurable batch size before re-evaluation
- Integration with look-ahead system

### 4. Pre-Load System (`src/hyper_swap_station/preload.py`)

**Purpose**: Verify and trigger RAM pre-loading before GPU swaps

**Interface**:
```python
class PreLoadSystem:
    def __init__(self, model_paths: dict[str, Path]):
        ...
    
    async def verify_in_ram(self, model: str) -> bool:
        """Check if model files are locked in RAM via vmtouch."""
        ...
    
    async def preload(self, model: str) -> PreLoadResult:
        """Trigger vmtouch locking for model files."""
        ...
    
    async def preload_all(self) -> dict[str, PreLoadResult]:
        """Pre-load all configured models at startup."""
        ...

@dataclass
class PreLoadResult:
    model: str
    success: bool
    files_locked: int
    bytes_locked: int
    error: str | None
```

**Key Features**:
- vmtouch status verification
- Async pre-loading with progress tracking
- Startup pre-load of all models
- Graceful degradation on failure

### 5. Look-Ahead Loader (`src/hyper_swap_station/lookahead.py`)

**Purpose**: Background pre-loading of predicted next model

**Interface**:
```python
class LookAheadLoader:
    def __init__(self, scheduler: PipelineScheduler, preload: PreLoadSystem):
        ...
    
    def predict_next(self) -> str | None:
        """Analyze queue depths to predict next model after current batch."""
        ...
    
    async def start_background_preload(self, model: str) -> None:
        """Begin async pre-loading in background task."""
        ...
    
    async def abort_preload(self) -> None:
        """Cancel current background pre-load if prediction changed."""
        ...
    
    async def wait_ready(self, model: str, timeout: float = 5.0) -> bool:
        """Wait for model to be ready in RAM."""
        ...
```

**Key Features**:
- Queue depth analysis for prediction
- Background asyncio task for pre-loading
- Abort capability for wrong predictions
- Timeout handling

### 6. System Prompt Cache (`src/hyper_swap_station/prompt_cache.py`)

**Purpose**: Cache tokenized system prompts to avoid re-tokenization

**Interface**:
```python
class SystemPromptCache:
    def __init__(self, max_size_mb: int = 100):
        ...
    
    def get(self, prompt: str, model: str) -> list[int] | None:
        """Return cached tokens or None if not cached."""
        ...
    
    def put(self, prompt: str, model: str, tokens: list[int]) -> None:
        """Store tokenized prompt, evicting LRU if needed."""
        ...
    
    def invalidate_model(self, model: str) -> int:
        """Clear all entries for a model, return count cleared."""
        ...
    
    def stats(self) -> CacheStats:
        """Return hit rate and memory usage."""
        ...

@dataclass
class CacheStats:
    hits: int
    misses: int
    hit_rate: float
    entries: int
    memory_bytes: int
```

**Key Features**:
- Hash-based key (prompt + model)
- LRU eviction policy
- Per-model invalidation
- Statistics tracking

### 7. Similarity Vote System (`src/hyper_swap_station/similarity_vote.py`)

**Purpose**: SLM-based deduplication with consensus voting

**Interface**:
```python
class SimilarityVoteSystem:
    def __init__(self, slm_models: list[str], consensus_threshold: int = 2):
        ...
    
    async def vote(self, master_list: MasterList) -> list[DuplicatePair]:
        """Run SLMs to identify duplicate pairs."""
        ...
    
    def merge(self, master_list: MasterList, pairs: list[DuplicatePair]) -> DeduplicatedList:
        """Merge duplicates, keeping most detailed version."""
        ...

@dataclass
class DuplicatePair:
    index_a: int
    index_b: int
    votes: int
    
@dataclass
class DeduplicatedList:
    items: list[MasterListItem]
    merge_history: list[MergeRecord]
    
@dataclass
class MergeRecord:
    kept_index: int
    merged_indices: list[int]
    reason: str
```

**Key Features**:
- Multi-SLM voting
- Configurable consensus threshold
- Merge history for provenance
- Detail-preserving merge strategy

### 8. Priority Vote System (`src/hyper_swap_station/priority_vote.py`)

**Purpose**: Rank items by relevance to Bridge context

**Interface**:
```python
class PriorityVoteSystem:
    def __init__(self, ranking_model: str, default_top_n: int = 20):
        ...
    
    async def rank(self, items: DeduplicatedList, bridge: str, top_n: int | None = None) -> RankedList:
        """Get model to rank items by Bridge relevance."""
        ...

@dataclass
class RankedList:
    items: list[RankedItem]
    bridge: str
    
@dataclass
class RankedItem:
    content: str
    rank: int
    relevance_score: float
    original_index: int
    source_model: str
    source_chunk: int
```

**Key Features**:
- Bridge context in ranking prompt
- Configurable top N
- Relevance scores
- Full provenance chain

### 9. Pipeline API (`src/hyper_swap_station/pipeline_api.py`)

**Purpose**: Job submission and status tracking

**Interface**:
```python
class PipelineAPI:
    def __init__(self, app: FastAPI):
        ...

# Endpoints added to existing FastAPI app:
# POST /pipeline/jobs - Submit new job
# GET /pipeline/jobs/{job_id} - Get job status
# GET /pipeline/jobs/{job_id}/results - Get final results

@dataclass
class JobSubmission:
    document: str
    bridge: str
    extraction_models: list[str] = ["llama_bls", "mistral_bls"]
    slm_models: list[str] = ["phi_bls"]
    ranking_model: str = "llama_bls"
    top_n: int = 20
    chunk_size: int = 2000
    chunk_overlap: int = 200

@dataclass
class JobStatus:
    job_id: str
    phase: str  # "chunking", "extraction", "deduplication", "ranking", "complete", "failed"
    progress: float  # 0.0 to 1.0
    partial_results: list[str] | None
    error: str | None

@dataclass
class JobResult:
    job_id: str
    ranked_items: list[RankedItem]
    stats: PipelineStats
    
@dataclass
class PipelineStats:
    total_chunks: int
    extraction_time_s: float
    dedup_time_s: float
    ranking_time_s: float
    models_used: list[str]
    swaps_performed: int
```

## Data Models

### Pipeline Configuration
```python
@dataclass
class PipelineConfig:
    extraction_models: list[str]
    slm_models: list[str]
    ranking_model: str
    batch_size: int = 8
    chunk_size: int = 2000
    chunk_overlap: int = 200
    consensus_threshold: int = 2
    top_n: int = 20
    look_ahead_enabled: bool = True
    prompt_cache_size_mb: int = 100
```

### Queue State
```python
@dataclass
class QueueState:
    queues: dict[str, int]  # model -> queue depth
    current_model: str | None
    current_batch_remaining: int
    look_ahead_target: str | None
    look_ahead_ready: bool
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Chunk Size Constraint
*For any* document and chunk configuration, all generated chunks (except possibly the last) should have length at most equal to the configured chunk_size
**Validates: Requirements 1.1**

### Property 2: Chunk Overlap Consistency
*For any* document producing multiple chunks, adjacent chunks should share exactly the configured overlap characters at their boundaries
**Validates: Requirements 1.3**

### Property 3: Chunk Structure Completeness
*For any* chunking operation, all returned chunk objects should contain index and content fields with valid values
**Validates: Requirements 1.4**

### Property 4: Model Processing Order
*For any* ensemble extraction with models [A, B], all chunks should be processed by model A before any chunk is processed by model B
**Validates: Requirements 2.1, 2.2**

### Property 5: Bridge Context Inclusion
*For any* extraction prompt generated by the system, the prompt should contain the user-specified Bridge context string
**Validates: Requirements 2.3**

### Property 6: Master List Attribution
*For any* extraction result added to the Master List, the item should include source_model and source_chunk fields identifying its origin
**Validates: Requirements 2.5**

### Property 7: Consensus Threshold Enforcement
*For any* set of duplicate pair votes and consensus threshold T, only pairs with votes >= T should be merged in the final deduplicated list
**Validates: Requirements 3.3**

### Property 8: Detail-Preserving Merge
*For any* pair of items identified as duplicates, the merged result should preserve the longer/more detailed version
**Validates: Requirements 3.4**

### Property 9: Ranking Output Bound
*For any* ranking operation with parameter top_n=N, the output list should contain at most N items
**Validates: Requirements 4.4**

### Property 10: Longest Queue Wins
*For any* scheduler state with non-empty queues, the selected winner model should be the one with the longest queue
**Validates: Requirements 5.2**

### Property 11: Batch Size Enforcement
*For any* scheduler batch processing cycle, at most batch_size requests should be processed before queue re-evaluation
**Validates: Requirements 5.3**

### Property 12: Pre-Load RAM Verification
*For any* model swap decision, the system should verify RAM lock status and trigger vmtouch if files are not locked before proceeding with GPU load
**Validates: Requirements 6.1, 6.2**

### Property 13: Look-Ahead Prediction Accuracy
*For any* look-ahead prediction that matches the actual next model, the target model should be ready in RAM when the swap occurs
**Validates: Requirements 7.3**

### Property 14: System Prompt Cache Round Trip
*For any* system prompt and model, storing then retrieving the tokenized prompt should return the same token sequence
**Validates: Requirements 8.1, 8.2**

### Property 15: Cache LRU Eviction
*For any* cache state at capacity, adding a new entry should evict the least-recently-used entry
**Validates: Requirements 8.3**

### Property 16: Job Status Response Format
*For any* job status request, the response should contain phase, progress, and partial_results fields
**Validates: Requirements 9.3**

### Property 17: Job Completion Provenance
*For any* completed job, the result should include full provenance (source_model, source_chunk) for each ranked item
**Validates: Requirements 9.4**

## Error Handling

### Document Processing Errors
- Empty document: Return error immediately without processing
- Document too large: Chunk normally, warn about processing time
- Invalid UTF-8: Attempt decode with replacement characters, log warning

### Extraction Errors
- Model timeout: Retry chunk up to 3 times, then skip with error marker
- Model unavailable: Queue for later, continue with other models
- Empty extraction: Log warning, continue (some chunks may have no relevant points)

### Deduplication Errors
- SLM timeout: Use partial votes, lower effective threshold
- Invalid vote format: Skip malformed votes, log for debugging
- No duplicates found: Pass through unchanged (valid case)

### Ranking Errors
- Ranking model failure: Return deduplicated list with error indicator
- Invalid ranking format: Attempt parse, fall back to original order
- Timeout: Return partial ranking if available

### Scheduler Errors
- Pre-load failure: Proceed with degraded performance, log warning
- Look-ahead abort: Clean up background task, no user impact
- Queue overflow: Reject new requests with 503, provide retry guidance

### Cache Errors
- Tokenization failure: Skip caching, proceed with fresh tokenization
- Memory limit exceeded: Aggressive LRU eviction, log warning
- Invalidation during use: Safe concurrent access via locks

## Testing Strategy

### Unit Testing Approach
- **Chunker**: Test boundary preservation, overlap calculation, edge cases (small docs, no paragraphs)
- **Ensemble Extractor**: Test model sequencing, Bridge inclusion, attribution tracking
- **Scheduler**: Test queue selection, batch processing, empty queue handling
- **Pre-Load System**: Test vmtouch verification, async loading, failure handling
- **Look-Ahead**: Test prediction logic, abort handling, timeout behavior
- **Prompt Cache**: Test store/retrieve, LRU eviction, invalidation
- **Similarity Vote**: Test consensus calculation, merge strategy
- **Priority Vote**: Test ranking format, top_n enforcement
- **Pipeline API**: Test job lifecycle, status updates, error responses

### Property-Based Testing Approach
Using **Hypothesis** for Python property-based testing:

- **Chunking Properties**: Generate random documents and configs, verify size/overlap constraints
- **Queue Properties**: Generate random request sequences, verify winner selection and batch limits
- **Cache Properties**: Generate random prompt sequences, verify round-trip and LRU behavior
- **Consensus Properties**: Generate random vote sets, verify threshold enforcement
- **Ranking Properties**: Generate random lists and N values, verify output bounds

**Configuration**: Each property-based test will run a minimum of 100 iterations.

### Integration Testing
- **End-to-End Pipeline**: Submit document, verify all phases complete, check provenance
- **Multi-Model Coordination**: Verify correct swap sequencing across extraction models
- **Failure Recovery**: Inject failures at each phase, verify graceful degradation
