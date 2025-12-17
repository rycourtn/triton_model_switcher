# Implementation Plan

- [x] 1. Set up project structure and dependencies
  - Create directory structure for scripts, configuration, and Python modules
  - Set up Python virtual environment with required dependencies (FastAPI, tritonclient, asyncio)
  - Install system dependencies (vmtouch, docker, huggingface-cli)
  - _Requirements: 1.1, 2.1, 3.1, 4.1_

- [x] 2. Implement model download system
  - [x] 2.1 Create download_models.sh script
    - Implement Hugging Face CLI integration for model downloading
    - Add selective file filtering for safetensor files only
    - Create organized directory structure in /home/user/models
    - _Requirements: 1.1, 1.2, 1.3, 1.4_
  
  - [ ]* 2.2 Write property test for model download completeness
    - **Property 2: Model Download Completeness**
    - **Validates: Requirements 1.1, 1.2, 1.3, 1.4**
  
  - [x] 2.3 Add integrity verification for downloaded models
    - Implement checksum validation for downloaded files
    - Add error handling for incomplete downloads
    - _Requirements: 1.5_

- [x] 3. Implement Triton configuration system
  - [x] 3.1 Create Model Configurator (create_configs.py)
    - Implement automatic Triton directory structure creation (/models/{name}/1/)
    - Generate config.pbtxt files with backend: vllm setting
    - Add model_transaction_policy { decoupled: True } configuration
    - _Requirements: 2.7_
  
  - [ ]* 3.2 Write property test for Triton configuration generation
    - **Property 11: Triton Configuration Generation**
    - **Validates: Requirements 2.7**
  
  - [x] 3.3 Create Triton container deployment script (start_triton.sh)
    - Implement Docker container startup with nvcr.io/nvidia/tritonserver:24.03-vllm-python-py3
    - Configure volume mounting for /home/user/models to /models
    - Set up port exposure (8000, 8001, 8002) and IPC host mode
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_
  
  - [ ]* 3.4 Write property test for container port accessibility
    - **Property 3: Container Port Accessibility**
    - **Validates: Requirements 2.4, 2.5, 2.6**

- [x] 4. Implement memory warmup system
  - [x] 4.1 Create warmup.sh script with vmtouch integration
    - Implement daemon-mode memory locking for safetensor files
    - Add ulimit validation and diagnostic reporting
    - Create completion sentinel file (/tmp/warmup_complete)
    - _Requirements: 3.1, 3.2, 3.3, 3.5_
  
  - [ ]* 4.2 Write property test for memory lock persistence
    - **Property 4: Memory Lock Persistence**
    - **Validates: Requirements 3.1, 3.3**

- [x] 5. Checkpoint - Ensure infrastructure components work
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement FastAPI Router core structure
  - [x] 6.1 Create router.py with FastAPI application setup
    - Set up FastAPI application with basic routing structure
    - Implement health check endpoint with startup coordination
    - Add sentinel file monitoring for warmup completion
    - _Requirements: 4.3, 3.5_
  
  - [ ]* 6.2 Write property test for health check coordination
    - **Property 12: Health Check Coordination**
    - **Validates: Requirements 3.5**
  
  - [x] 6.3 Implement authentication middleware
    - Add X-API-KEY header validation
    - Implement request rejection with HTTP 401 for invalid auth
    - Add security logging without credential exposure
    - _Requirements: 4.1, 4.2, 4.4, 4.5_
  
  - [ ]* 6.4 Write property test for authentication enforcement
    - **Property 1: Authentication Enforcement**
    - **Validates: Requirements 4.1, 4.2**

- [x] 7. Implement queue management system
  - [x] 7.1 Create async queue manager
    - Implement priority-based request queuing
    - Add current model preference logic
    - Implement FIFO ordering within priority levels
    - _Requirements: 5.1, 5.5_
  
  - [ ]* 7.2 Write property test for request priority ordering
    - **Property 5: Request Priority Ordering**
    - **Validates: Requirements 5.1, 5.2**
  
  - [x] 7.3 Implement intelligent scheduler
    - Add convoy scheduling logic (finish current model work first)
    - Implement swap triggering based on queue analysis
    - Add anti-thrashing protection with configurable 10-second dwell time
    - _Requirements: 5.1, 5.2, 5.6_
  
  - [ ]* 7.4 Write property test for anti-thrashing dwell time
    - **Property 13: Anti-Thrashing Dwell Time**
    - **Validates: Requirements 5.6**

- [x] 8. Implement Triton interface and model management
  - [x] 8.1 Create Triton API client using tritonclient
    - Implement model loading/unloading via Triton Python client management API
    - Add request forwarding to /v2/models/{model}/generate endpoint using tritonclient
    - Implement response standardization with built-in connection pooling and error parsing
    - _Requirements: 7.1, 7.2, 7.3_
  
  - [ ]* 8.2 Write property test for model swap sequence
    - **Property 6: Model Swap Sequence**
    - **Validates: Requirements 5.3**
  
  - [ ]* 8.3 Write property test for request forwarding consistency
    - **Property 8: Request Forwarding Consistency**
    - **Validates: Requirements 7.1**
  
  - [x] 8.4 Implement idle timeout management
    - Add 60-minute idle timeout for automatic model unloading
    - Implement VRAM cleanup when queue remains empty
    - _Requirements: 5.4_
  
  - [ ]* 8.5 Write property test for idle timeout behavior
    - **Property 10: Idle Timeout Behavior**
    - **Validates: Requirements 5.4**

- [x] 9. Implement observability and monitoring
  - [x] 9.1 Create stats collection system
    - Implement GPU memory parsing from Triton metrics (port 8002)
    - Add queue depth monitoring
    - Create current model tracking
    - _Requirements: 6.1, 6.2, 6.3_
  
  - [x] 9.2 Implement /stats endpoint
    - Create JSON response with current_model, queue_depth, gpu_memory fields
    - Add error handling for partial data with error indicators
    - _Requirements: 6.1, 6.2, 6.4, 6.5_
  
  - [ ]* 9.3 Write property test for stats response format
    - **Property 7: Stats Response Format**
    - **Validates: Requirements 6.1, 6.2, 6.4**

- [x] 10. Implement response handling and error management
  - [x] 10.1 Create response standardization system
    - Implement consistent JSON response format across models
    - Add error handling with appropriate HTTP status codes
    - Maintain response format consistency
    - _Requirements: 7.2, 7.3, 7.4_
  
  - [ ]* 10.2 Write property test for response format standardization
    - **Property 9: Response Format Standardization**
    - **Validates: Requirements 7.2, 7.3**
  
  - [x] 10.3 Implement comprehensive error handling
    - Add model loading failure handling with graceful degradation
    - Implement GPU memory exhaustion recovery
    - Add queue overflow handling with retry guidance
    - _Requirements: 7.4, 7.5_

- [x] 11. Integration and system testing
  - [x] 11.1 Create end-to-end integration tests
    - Test complete request lifecycle from authentication to response
    - Verify container integration and model management
    - Test memory system integration and swap performance
    - _Requirements: All requirements_
  
  - [ ]* 11.2 Write unit tests for core components
    - Create unit tests for authentication middleware
    - Write unit tests for queue manager and scheduler logic
    - Add unit tests for stats collection and error handlers
    - _Requirements: All requirements_

- [x] 12. Final checkpoint - Complete system validation
  - Ensure all tests pass, ask the user if questions arise.