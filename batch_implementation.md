Implementation Complete: Global Model-Centric Batch Queue
New Files Created:
src/hyper_swap_station/global_batch_queue.py

GlobalBatchQueue class that groups InferenceTask objects by model
Tasks have futures that jobs can await
Methods: submit(), submit_batch(), get_next_model(), drain_model()
src/hyper_swap_station/batch_scheduler.py

BatchScheduler that processes the global queue model-by-model
Picks model with most pending tasks
Loads model once → drains ALL its tasks → unloads → next model
Runs as background task
Updated Files:
src/hyper_swap_station/ensemble_extractor.py

Added submit_extraction_tasks() - fires off all tasks immediately, returns futures
Added await_extraction_results() - waits for futures, builds master list
Added extract_batch() - convenience method for batch mode
Legacy extract() preserved for backward compatibility
src/hyper_swap_station/similarity_vote.py

Added submit_vote_tasks(), await_vote_results(), deduplicate_batch()
Same pattern as extractor
src/hyper_swap_station/priority_vote.py

Added submit_vote_tasks(), await_vote_results(), rank_batch()
Same pattern
src/hyper_swap_station/pipeline_api.py

Added BatchPipelineJobManager that uses the global batch queue
Jobs submit ALL tasks to queue immediately, await their futures
Legacy PipelineJobManager preserved
New endpoint: GET /pipeline/queue/stats
src/hyper_swap_station/router.py

Added batch scheduler callbacks
Starts batch scheduler in lifespan
Stops batch scheduler on shutdown
How It Works Now:
Job A submits → Tasks go to GlobalBatchQueue (grouped by model)
Job B submits → Tasks go to GlobalBatchQueue (grouped by model)
Job C submits → Tasks go to GlobalBatchQueue (grouped by model)

BatchScheduler runs:
  1. Picks model with most tasks (e.g., Mistral has 50 tasks)
  2. Loads Mistral ONCE
  3. Processes ALL 50 Mistral tasks (from jobs A, B, C)
  4. Unloads Mistral
  5. Picks next model (e.g., Llama has 30 tasks)
  6. Loads Llama ONCE
  7. Processes ALL 30 Llama tasks
  8. ...continues...

Each job awaits its specific futures and proceeds