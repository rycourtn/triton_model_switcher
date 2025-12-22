ryan-courtney@ryan-courtney-MS-7D75:~/Desktop/router$ uv run uvicorn src.hyper_swap_station.router:app --host 0.0.0.0 --port 9000
INFO:     Started server process [1120493]
INFO:     Waiting for application startup.
2025-12-22 11:35:28,701 - src.hyper_swap_station.router - INFO - Starting Hyper-Swap Inference Station router...
2025-12-22 11:35:28,701 - src.hyper_swap_station.router - INFO - Warmup sentinel file found - system ready for requests
2025-12-22 11:35:28,709 - src.hyper_swap_station.triton_client - INFO - Triton client initialized, connecting to http://localhost:8000
2025-12-22 11:35:28,709 - src.hyper_swap_station.model_manager - INFO - Model manager initialized
2025-12-22 11:35:28,709 - src.hyper_swap_station.router - INFO - Model manager initialized and scheduler started
2025-12-22 11:35:28,709 - src.hyper_swap_station.router - INFO - No model paths found for pre-loading, skipping pre-load system
2025-12-22 11:35:28,709 - src.hyper_swap_station.router - INFO - Pipeline job manager configured with model callbacks
2025-12-22 11:35:28,709 - src.hyper_swap_station.scheduler - INFO - Scheduler started
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:9000 (Press CTRL+C to quit)
2025-12-22 11:35:33,882 - src.hyper_swap_station.router - INFO - Authentication successful - client=127.0.0.1 method=GET path=/pipeline/jobs/
INFO:     127.0.0.1:39818 - "GET /pipeline/jobs/ HTTP/1.1" 307 Temporary Redirect
2025-12-22 11:37:06,440 - src.hyper_swap_station.router - INFO - Authentication successful - client=127.0.0.1 method=GET path=/pipeline/jobs/
INFO:     127.0.0.1:48508 - "GET /pipeline/jobs/ HTTP/1.1" 307 Temporary Redirect
2025-12-22 11:37:21,308 - src.hyper_swap_station.router - INFO - Authentication successful - client=127.0.0.1 method=POST path=/pipeline/jobs
2025-12-22 11:37:21,309 - src.hyper_swap_station.pipeline_api - INFO - Job aad03130-2af3-4fb5-b81c-48075966e865 submitted for document processing
2025-12-22 11:37:21,309 - src.hyper_swap_station.pipeline_api - INFO - Job aad03130-2af3-4fb5-b81c-48075966e865: Chunking complete, 1 chunks
2025-12-22 11:37:21,309 - src.hyper_swap_station.ensemble_extractor - INFO - Starting ensemble extraction with 2 models on 1 chunks, Bridge: 'Military Logistics'
2025-12-22 11:37:21,309 - src.hyper_swap_station.ensemble_extractor - INFO - Swapping from 'None' to 'llama_bls'
2025-12-22 11:37:21,309 - src.hyper_swap_station.queue_manager - INFO - Enqueued request req-1-20251222113721309546 for model 'llama_bls' with priority DIFFERENT_MODEL
INFO:     127.0.0.1:39712 - "POST /pipeline/jobs HTTP/1.1" 200 OK
2025-12-22 11:37:21,334 - src.hyper_swap_station.scheduler - INFO - Swapping model from 'None' to 'llama_bls'
2025-12-22 11:37:21,334 - src.hyper_swap_station.scheduler - INFO - Loading model 'llama_bls'...
2025-12-22 11:37:21,340 - httpx - INFO - HTTP Request: GET http://localhost:8002/metrics "HTTP/1.1 200 OK"
2025-12-22 11:37:21,341 - src.hyper_swap_station.triton_client - INFO - GPU memory before load: 1.10 GB used / 31.84 GB total (30.74 GB free)
2025-12-22 11:37:21,341 - src.hyper_swap_station.triton_client - INFO - Loading model 'llama_bls' via Triton management API
2025-12-22 11:37:27,362 - src.hyper_swap_station.triton_client - INFO - Model 'llama_bls' loaded and ready
2025-12-22 11:37:27,362 - src.hyper_swap_station.queue_manager - INFO - Current model changed from 'None' to 'llama_bls'
2025-12-22 11:37:27,362 - src.hyper_swap_station.scheduler - INFO - Model 'llama_bls' loaded successfully
2025-12-22 11:37:27,362 - src.hyper_swap_station.queue_manager - INFO - Dequeued request req-1-20251222113721309546 for model 'llama_bls' (priority: CURRENT_MODEL)
2025-12-22 11:37:27,367 - httpx - INFO - HTTP Request: POST http://localhost:8000/v2/models/llama_bls/generate "HTTP/1.1 400 Bad Request"
2025-12-22 11:37:27,367 - src.hyper_swap_station.triton_client - ERROR - Inference request failed with status 400: {"error":"Error: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/llama_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\n"}
2025-12-22 11:37:28,319 - src.hyper_swap_station.ensemble_extractor - INFO - Swapped to model 'llama_bls'
2025-12-22 11:37:28,319 - src.hyper_swap_station.queue_manager - INFO - Enqueued request req-2-20251222113728319211 for model 'llama_bls' with priority CURRENT_MODEL
2025-12-22 11:37:28,370 - src.hyper_swap_station.queue_manager - INFO - Dequeued request req-2-20251222113728319211 for model 'llama_bls' (priority: CURRENT_MODEL)
2025-12-22 11:37:28,372 - httpx - INFO - HTTP Request: POST http://localhost:8000/v2/models/llama_bls/generate "HTTP/1.1 400 Bad Request"
2025-12-22 11:37:28,373 - src.hyper_swap_station.triton_client - ERROR - Inference request failed with status 400: {"error":"Error: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/llama_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\n"}
2025-12-22 11:37:28,373 - src.hyper_swap_station.error_handler - ERROR - Inference error for model 'llama_bls': Inference request failed with status 400: {"error":"Error: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/llama_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\n"}
2025-12-22 11:37:28,373 - src.hyper_swap_station.router - ERROR - Pipeline generate failed: Inference failed: Inference request failed with status 400: {"error":"Error: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/llama_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\n"}. Please retry.
2025-12-22 11:37:28,373 - src.hyper_swap_station.ensemble_extractor - ERROR - Extraction failed for chunk 0 with model 'llama_bls': Inference failed: Inference request failed with status 400: {"error":"Error: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/llama_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Llama_3_1_8B_Instruct_trt - Error when running inference: Failed for execute the inference request. Model 'Llama_3_1_8B_Instruct_trt' is not ready.\n"}. Please retry.
2025-12-22 11:37:28,373 - src.hyper_swap_station.ensemble_extractor - INFO - Model 'llama_bls' extracted 0 points from 1 chunks
2025-12-22 11:37:28,373 - src.hyper_swap_station.ensemble_extractor - INFO - Swapping from 'llama_bls' to 'mistral_bls'
2025-12-22 11:37:28,373 - src.hyper_swap_station.queue_manager - INFO - Enqueued request req-3-20251222113728373275 for model 'mistral_bls' with priority DIFFERENT_MODEL
2025-12-22 11:37:28,474 - src.hyper_swap_station.scheduler - INFO - Swap triggered: current model 'llama_bls' has no pending requests, next model 'mistral_bls' has requests waiting
2025-12-22 11:37:28,474 - src.hyper_swap_station.scheduler - INFO - Swapping model from 'llama_bls' to 'mistral_bls'
2025-12-22 11:37:28,474 - src.hyper_swap_station.scheduler - INFO - Unloading model 'llama_bls'...
2025-12-22 11:37:28,474 - src.hyper_swap_station.triton_client - INFO - Unloading model 'llama_bls' via Triton management API
2025-12-22 11:37:28,479 - httpx - INFO - HTTP Request: GET http://localhost:8002/metrics "HTTP/1.1 200 OK"
2025-12-22 11:37:28,479 - src.hyper_swap_station.triton_client - INFO - GPU memory before unload: 1.09 GB
2025-12-22 11:37:28,480 - src.hyper_swap_station.triton_client - INFO - Model 'llama_bls' reported unloaded after 1 checks
2025-12-22 11:37:28,480 - src.hyper_swap_station.triton_client - INFO - Waiting for GPU memory to be released...
2025-12-22 11:37:29,485 - httpx - INFO - HTTP Request: GET http://localhost:8002/metrics "HTTP/1.1 200 OK"
2025-12-22 11:37:29,486 - src.hyper_swap_station.triton_client - INFO - GPU memory released: 1.09 GB
2025-12-22 11:37:29,486 - src.hyper_swap_station.queue_manager - INFO - Current model changed from 'llama_bls' to 'None'
2025-12-22 11:37:29,486 - src.hyper_swap_station.scheduler - INFO - Model 'llama_bls' unloaded successfully
2025-12-22 11:37:29,486 - src.hyper_swap_station.scheduler - INFO - Loading model 'mistral_bls'...
2025-12-22 11:37:29,490 - httpx - INFO - HTTP Request: GET http://localhost:8002/metrics "HTTP/1.1 200 OK"
2025-12-22 11:37:29,490 - src.hyper_swap_station.triton_client - INFO - GPU memory before load: 1.09 GB used / 31.84 GB total (30.75 GB free)
2025-12-22 11:37:29,490 - src.hyper_swap_station.triton_client - INFO - Loading model 'mistral_bls' via Triton management API
2025-12-22 11:37:34,513 - src.hyper_swap_station.triton_client - INFO - Model 'mistral_bls' loaded and ready
2025-12-22 11:37:34,513 - src.hyper_swap_station.queue_manager - INFO - Current model changed from 'None' to 'mistral_bls'
2025-12-22 11:37:34,513 - src.hyper_swap_station.scheduler - INFO - Model 'mistral_bls' loaded successfully
2025-12-22 11:37:34,513 - src.hyper_swap_station.queue_manager - INFO - Dequeued request req-3-20251222113728373275 for model 'mistral_bls' (priority: CURRENT_MODEL)
2025-12-22 11:37:34,516 - httpx - INFO - HTTP Request: POST http://localhost:8000/v2/models/mistral_bls/generate "HTTP/1.1 400 Bad Request"
2025-12-22 11:37:34,516 - src.hyper_swap_station.triton_client - ERROR - Inference request failed with status 400: {"error":"Error: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/mistral_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\n"}
2025-12-22 11:37:35,383 - src.hyper_swap_station.ensemble_extractor - INFO - Swapped to model 'mistral_bls'
2025-12-22 11:37:35,383 - src.hyper_swap_station.queue_manager - INFO - Enqueued request req-4-20251222113735383326 for model 'mistral_bls' with priority CURRENT_MODEL
2025-12-22 11:37:35,420 - src.hyper_swap_station.queue_manager - INFO - Dequeued request req-4-20251222113735383326 for model 'mistral_bls' (priority: CURRENT_MODEL)
2025-12-22 11:37:35,422 - httpx - INFO - HTTP Request: POST http://localhost:8000/v2/models/mistral_bls/generate "HTTP/1.1 400 Bad Request"
2025-12-22 11:37:35,423 - src.hyper_swap_station.triton_client - ERROR - Inference request failed with status 400: {"error":"Error: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/mistral_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\n"}
2025-12-22 11:37:35,423 - src.hyper_swap_station.error_handler - ERROR - Inference error for model 'mistral_bls': Inference request failed with status 400: {"error":"Error: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/mistral_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\n"}
2025-12-22 11:37:35,423 - src.hyper_swap_station.router - ERROR - Pipeline generate failed: Inference failed: Inference request failed with status 400: {"error":"Error: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/mistral_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\n"}. Please retry.
2025-12-22 11:37:35,423 - src.hyper_swap_station.ensemble_extractor - ERROR - Extraction failed for chunk 0 with model 'mistral_bls': Inference failed: Inference request failed with status 400: {"error":"Error: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\nTraceback (most recent call last):\n  File \"/models/mistral_bls/1/model.py\", line 65, in execute\n    raise pb_utils.TritonModelException(infer_response.error().message())\nc_python_backend_utils.TritonModelException: Model Mistral_7B_Instruct_v0_3_trt - Error when running inference: Failed for execute the inference request. Model 'Mistral_7B_Instruct_v0_3_trt' is not ready.\n"}. Please retry.
2025-12-22 11:37:35,423 - src.hyper_swap_station.ensemble_extractor - INFO - Model 'mistral_bls' extracted 0 points from 1 chunks
2025-12-22 11:37:35,423 - src.hyper_swap_station.ensemble_extractor - INFO - Ensemble extraction complete: 0 total points from 2 models in 14.11s
2025-12-22 11:37:35,423 - src.hyper_swap_station.pipeline_api - INFO - Job aad03130-2af3-4fb5-b81c-48075966e865: Extraction complete, 0 items extracted
2025-12-22 11:37:35,423 - src.hyper_swap_station.pipeline_api - ERROR - Job aad03130-2af3-4fb5-b81c-48075966e865 failed: No master list available for deduplication
2025-12-22 11:40:07,505 - src.hyper_swap_station.router - INFO - Authentication successful - client=127.0.0.1 method=GET path=/pipeline/jobs/aad03130-2af3-4fb5-b81c-48075966e865
INFO:     127.0.0.1:46958 - "GET /pipeline/jobs/aad03130-2af3-4fb5-b81c-48075966e865 HTTP/1.1" 200 OK
