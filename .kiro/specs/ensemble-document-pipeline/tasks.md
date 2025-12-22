# Implementation Plan

- [-] 1. Implement Document Chunker
  - [x] 1.1 Create chunker module with configurable size and overlap
    - Create `src/hyper_swap_station/chunker.py`
    - Implement `Chunk` dataclass with index, content, start_char, end_char fields
    - Implement `Chunker` class with chunk_size and overlap parameters
    - Add paragraph boundary detection logic
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_
  
  - [ ]* 1.2 Write property test for chunk size constraint
    - **Property 1: Chunk Size Constraint**
    - **Validates: Requirements 1.1**
  
  - [ ]* 1.3 Write property test for chunk overlap consistency
    - **Property 2: Chunk Overlap Consistency**
    - **Validates: Requirements 1.3**
  
  - [ ]* 1.4 Write property test for chunk structure completeness
    - **Property 3: Chunk Structure Completeness**
    - **Validates: Requirements 1.4**

- [x] 2. Implement System Prompt Cache
  - [x] 2.1 Create prompt cache module with LRU eviction
    - Create `src/hyper_swap_station/prompt_cache.py`
    - Implement `CacheStats` dataclass
    - Implement `SystemPromptCache` class with hash-based keys
    - Add LRU eviction when max_size_mb exceeded
    - Add per-model invalidation support
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_
  
  - [ ]* 2.2 Write property test for cache round trip
    - **Property 14: System Prompt Cache Round Trip**
    - **Validates: Requirements 8.1, 8.2**
  
  - [ ]* 2.3 Write property test for LRU eviction
    - **Property 15: Cache LRU Eviction**
    - **Validates: Requirements 8.3**

- [x] 3. Implement Pre-Load System
  - [x] 3.1 Create pre-load module with vmtouch integration
    - Create `src/hyper_swap_station/preload.py`
    - Implement `PreLoadResult` dataclass
    - Implement `PreLoadSystem` class with verify_in_ram and preload methods
    - Add async preload_all for startup
    - Add graceful degradation on failure
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_
  
  - [ ]* 3.2 Write property test for pre-load RAM verification
    - **Property 12: Pre-Load RAM Verification**
    - **Validates: Requirements 6.1, 6.2**

- [x] 4. Checkpoint - Ensure foundation components work
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement Pipeline Scheduler
  - [x] 5.1 Create pipeline scheduler with per-model queues
    - Create `src/hyper_swap_station/pipeline_scheduler.py`
    - Implement `PipelineRequest` dataclass
    - Implement `PipelineScheduler` class with model-specific queues
    - Add longest-queue-wins selection logic
    - Add configurable batch size processing
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5_
  
  - [ ]* 5.2 Write property test for longest queue wins
    - **Property 10: Longest Queue Wins**
    - **Validates: Requirements 5.2**
  
  - [ ]* 5.3 Write property test for batch size enforcement
    - **Property 11: Batch Size Enforcement**
    - **Validates: Requirements 5.3**

- [x] 6. Implement Look-Ahead Loader
  - [x] 6.1 Create look-ahead module with background pre-loading
    - Create `src/hyper_swap_station/lookahead.py`
    - Implement `LookAheadLoader` class with predict_next method
    - Add background asyncio task for pre-loading
    - Add abort capability for wrong predictions
    - Add timeout handling for wait_ready
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_
  
  - [ ]* 6.2 Write property test for look-ahead prediction accuracy
    - **Property 13: Look-Ahead Prediction Accuracy**
    - **Validates: Requirements 7.3**

- [x] 7. Checkpoint - Ensure scheduler components work
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Implement Ensemble Extractor
  - [x] 8.1 Create ensemble extractor with model sequencing
    - Create `src/hyper_swap_station/ensemble_extractor.py`
    - Implement `ExtractionResult`, `MasterListItem`, `MasterList` dataclasses
    - Implement `EnsembleExtractor` class with extract method
    - Add Bridge context to extraction prompts
    - Add source attribution tracking
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_
  
  - [ ]* 8.2 Write property test for model processing order
    - **Property 4: Model Processing Order**
    - **Validates: Requirements 2.1, 2.2**
  
  - [ ]* 8.3 Write property test for Bridge context inclusion
    - **Property 5: Bridge Context Inclusion**
    - **Validates: Requirements 2.3**
  
  - [ ]* 8.4 Write property test for master list attribution
    - **Property 6: Master List Attribution**
    - **Validates: Requirements 2.5**

- [x] 9. Implement Similarity Vote System
  - [x] 9.1 Create similarity vote module with consensus logic
    - Create `src/hyper_swap_station/similarity_vote.py`
    - Implement `DuplicatePair`, `MergeRecord`, `DeduplicatedList` dataclasses
    - Implement `SimilarityVoteSystem` class with vote and merge methods
    - Add configurable consensus threshold
    - Add detail-preserving merge strategy
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_
  
  - [ ]* 9.2 Write property test for consensus threshold enforcement
    - **Property 7: Consensus Threshold Enforcement**
    - **Validates: Requirements 3.3**
  
  - [ ]* 9.3 Write property test for detail-preserving merge
    - **Property 8: Detail-Preserving Merge**
    - **Validates: Requirements 3.4**

- [x] 10. Implement Priority Vote System
  - [x] 10.1 Create priority vote module with ranking
    - Create `src/hyper_swap_station/priority_vote.py`
    - Implement `RankedItem`, `RankedList` dataclasses
    - Implement `PriorityVoteSystem` class with rank method
    - Add Bridge context to ranking prompts
    - Add configurable top_n parameter
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_
  
  - [ ]* 10.2 Write property test for ranking output bound
    - **Property 9: Ranking Output Bound**
    - **Validates: Requirements 4.4**

- [x] 11. Checkpoint - Ensure processing components work
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Implement Pipeline API
  - [x] 12.1 Create pipeline API with job management
    - Create `src/hyper_swap_station/pipeline_api.py`
    - Implement `JobSubmission`, `JobStatus`, `JobResult`, `PipelineStats` dataclasses
    - Add POST /pipeline/jobs endpoint for job submission
    - Add GET /pipeline/jobs/{job_id} endpoint for status
    - Add GET /pipeline/jobs/{job_id}/results endpoint for results
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_
  
  - [ ]* 12.2 Write property test for job status response format
    - **Property 16: Job Status Response Format**
    - **Validates: Requirements 9.3**
  
  - [ ]* 12.3 Write property test for job completion provenance
    - **Property 17: Job Completion Provenance**
    - **Validates: Requirements 9.4**

- [x] 13. Integrate Pipeline with Router
  - [x] 13.1 Wire pipeline API into existing FastAPI router
    - Update `src/hyper_swap_station/router.py` to include pipeline routes
    - Add pipeline configuration to startup
    - Integrate pre-load system with existing warmup
    - Add prompt cache to Triton client calls
    - _Requirements: All_

- [x] 14. Final Checkpoint - Complete system validation
  - Ensure all tests pass, ask the user if questions arise.
