# Pipeline API Request Flow

## Request: POST /pipeline/jobs

```
curl -X POST http://localhost:9000/pipeline/jobs \
  -H "X-API-KEY: my-secret-key" \
  -d '{"document": "...", "bridge": "Military History", "extraction_models": ["mistral_bls", "llama_bls"], ...}'
```

---

## Flow Diagram

```
HTTP Request
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ router.py                                                                    │
│ FastAPI app entry point. Validates X-API-KEY header via AuthenticationMiddle│
│ware. Routes /pipeline/* requests to the pipeline_router from pipeline_api.  │
│ Configures job_manager with swap/generate callbacks at startup.             │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ pipeline_api.py                                                              │
│ Defines POST /pipeline/jobs endpoint. Creates PipelineJob with submission   │
│ params, stores in job_manager._jobs dict, returns job_id immediately.       │
│ Spawns asyncio.create_task(_execute_job) to run pipeline in background.     │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼ (Background Task)
┌─────────────────────────────────────────────────────────────────────────────┐
│ pipeline_api.py → _execute_job()                                            │
│ Orchestrates 4 phases: chunking → extraction → deduplication → ranking.     │
│ Each phase updates job.phase and job.progress. Catches exceptions and sets  │
│ job.error on failure.                                                       │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 1: CHUNKING                                                           │
│ chunker.py                                                                   │
│ Splits document into overlapping chunks (default 2000 chars, 200 overlap).  │
│ Returns list of Chunk objects with index, content, start/end positions.     │
│ Pure Python, no model calls needed.                                         │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 2: EXTRACTION                                                         │
│ ensemble_extractor.py                                                        │
│ For each model in extraction_models, calls swap_callback then generate_     │
│ callback for each chunk. Builds prompt asking for JSON array of key points. │
│ Parses JSON responses, creates MasterList with all extracted points.        │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     │ swap_callback(model)
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ router.py → _pipeline_swap_model_callback()                                  │
│ Unloads current model via model_manager.scheduler.unload_model() to free    │
│ VRAM. Waits 2 seconds. Then loads new model via scheduler.load_model().     │
│ Returns True if swap succeeded.                                             │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ scheduler.py → load_model() / unload_model()                                 │
│ Manages model state (IDLE/PROCESSING/SWAPPING). Calls _load_model_callback  │
│ or _unload_model_callback which are set by model_manager during init.       │
│ Updates _current_model_info and queue state.                                │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ model_manager.py → _load_model_callback() / _unload_model_callback()         │
│ Thin wrappers that call triton_client.load_model() or unload_model().       │
│ Returns True on success, False on ModelLoadError/ModelUnloadError.          │
│ These callbacks are wired up in model_manager.initialize().                 │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ triton_client.py → load_model() / unload_model()                             │
│ Makes HTTP POST to Triton's /v2/repository/models/{name}/load or /unload.   │
│ For BLS models, first loads the TRT dependency (e.g., mistral_bls needs     │
│ Mistral_7B_Instruct_v0_3_trt loaded first). Waits for model to be READY.    │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Triton Inference Server (port 8000)                                          │
│ Loads TRT-LLM engine into GPU VRAM (~30GB for 8B model). Engine was pre-    │
│ compiled from HuggingFace model. BLS model is Python wrapper that handles   │
│ tokenization and calls the TRT engine.                                      │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     │ generate_callback(model, prompt)
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ router.py → _pipeline_generate_callback()                                    │
│ Calls model_manager.submit_request() with prompt and waits for result.      │
│ Returns the generated text from result["text"]. Raises exception on error.  │
│ This is how the pipeline actually gets LLM responses.                       │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ model_manager.py → submit_request()                                          │
│ Enqueues request via queue_manager.enqueue(). If wait_for_result=True,      │
│ awaits the request's completion future. Handles ModelLoadError and          │
│ InferenceError with recovery actions.                                       │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ queue_manager.py → enqueue()                                                 │
│ Creates InferenceRequest with unique ID, adds to priority queue. Requests   │
│ for currently loaded model get higher priority (convoy scheduling).         │
│ Returns request object with completion future.                              │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ scheduler.py → schedule_iteration() (background loop)                        │
│ Dequeues next request, checks if model swap needed. Calls process_request   │
│ callback which invokes triton_client.generate(). Sets result on request's   │
│ completion future.                                                          │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ triton_client.py → generate()                                                │
│ Makes HTTP POST to Triton's /v2/models/{model}/generate with text_input     │
│ and max_tokens. Returns the text_output from Triton's JSON response.        │
│ This is the actual LLM inference call.                                      │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼ (Back to extraction)
┌─────────────────────────────────────────────────────────────────────────────┐
│ ensemble_extractor.py → parse_extraction_response()                          │
│ Parses JSON array from LLM response using bracket depth matching. Filters   │
│ out short strings (<5 chars). Deduplicates by normalized lowercase.         │
│ Returns list of extracted key points.                                       │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 3: DEDUPLICATION                                                      │
│ similarity_vote.py                                                           │
│ Presents MasterList to SLM models, asks each to identify duplicate pairs.   │
│ Counts votes per pair. Merges pairs meeting consensus threshold (default 2).│
│ Keeps most detailed version (longer content). Returns DeduplicatedList.     │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 4: RANKING                                                            │
│ priority_vote.py                                                             │
│ Presents DeduplicatedList to ranking model with Bridge context. Asks for    │
│ top N most relevant items with relevance scores (0.0-1.0). Parses RANK      │
│ format from response. Returns RankedList with provenance info.              │
└─────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ pipeline_api.py → job.set_phase(COMPLETE)                                    │
│ Stores final RankedList in job.ranked_list. Sets phase to COMPLETE.         │
│ Client can poll GET /pipeline/jobs/{id} for status or GET /pipeline/jobs/   │
│ {id}/results for final ranked items with full provenance.                   │
└─────────────────────────────────────────────────────────────────────────────┘

---

## Current Issue

The job fails at extraction phase with "No master list available for deduplication".

This means `ensemble_extractor.extract()` returned an empty MasterList, which happens when:
1. The swap_callback fails to load models
2. The generate_callback fails to get responses
3. The response parsing finds no valid JSON arrays

The logs show the swap callback is being called but the model loading may not be completing successfully before generate is called.



I am encountering a race condition in my local inference pipeline where the extraction phase completes with an empty list, causing the deduplication phase to fail ("No master list available"). This is happening because the code is proceeding to the next step before the previous step (model loading or generation) is actually finished.

Please refactor the code to enforce blocking synchronization for the GPU operations. Specifically, make these three changes:

1. Implement "Poll-to-Ready" in the Triton Client In triton_client.py (and specifically the load_model function), remove any arbitrary time.sleep() calls. Replace them with a while loop that explicitly polls the Triton health endpoint (/v2/models/{model_name}/ready). The function should block and not return True until Triton responds with a 200 OK status confirming the model is ready.

2. Increase Generation Timeouts In triton_client.py, update the generate function's HTTP request to have a much longer read timeout (set it to at least 120 seconds). I am running on a single local GPU, so inference takes longer than standard web timeouts allow.

3. Enforce Serial Execution in the Pipeline Job In pipeline_api.py (inside the _execute_job function), ensure that the pipeline phases are executed serially.

Do not use asyncio.create_task() for the individual phases (extraction, deduplication, ranking).

Instead, use await ensemble_extractor.extract(...) directly.

Ensure the code does not proceed to deduplicate until extract has returned a non-empty list.