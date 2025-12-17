# Design Document: Hyper-Swap Local Inference Station

## Overview

The Hyper-Swap Local Inference Station is a high-performance AI inference system designed for local deployment on Linux workstations with NVIDIA RTX 5090 GPUs. The system implements a "scale-to-one" architecture that maximizes single-GPU utilization through intelligent model swapping, memory pre-loading, and convoy-style request scheduling.

The core innovation is sub-second model swapping achieved through RAM caching (vmtouch) combined with PCIe 5.0 bandwidth, enabling dynamic workload adaptation without the overhead of keeping multiple models in VRAM simultaneously.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    Client[Client Applications] --> Router[FastAPI Router]
    Router --> Queue[Async Request Queue]
    Queue --> Scheduler[Intelligent Scheduler]
    Scheduler --> Triton[Triton Inference Server]
    
    subgraph "Memory Hierarchy"
        Storage[Model Storage<br/>/home/user/models] --> RAM[RAM Cache<br/>vmtouch locks]
        RAM --> VRAM[GPU VRAM<br/>Active Model]
    end
    
    subgraph "Monitoring"
        Metrics[Triton Metrics<br/>:8002] --> Stats[Stats Collector]
        Stats --> Dashboard[/stats Endpoint]
    end
    
    Triton --> VRAM
    RAM --> Triton
    Scheduler --> Metrics
```

### Component Interaction Flow

1. **Request Ingestion**: FastAPI router validates authentication and queues requests
2. **Intelligent Scheduling**: Scheduler prioritizes current model requests, triggers swaps when beneficial
3. **Model Management**: Triton server loads/unloads models with explicit control
4. **Memory Optimization**: vmtouch maintains model files in RAM for fast access
5. **Observability**: Real-time metrics collection and dashboard reporting

## Components and Interfaces

### 1. Model Download System (`download_models.sh`)

**Purpose**: Automated model acquisition and storage management

**Interface**:
- Input: Hugging Face model identifiers
- Output: Local model files in `/home/user/models`
- Dependencies: `huggingface-cli`

**Key Features**:
- Selective file downloading (safetensors only)
- Integrity verification
- Organized directory structure

### 2. Container Deployment System (`start_triton.sh`)

**Purpose**: Triton Inference Server containerized deployment

**Interface**:
- Input: Container configuration parameters
- Output: Running Triton server with exposed ports
- Dependencies: Docker, NVIDIA Container Runtime

**Key Features**:
- Volume mounting for model access
- IPC host mode for PyTorch compatibility
- Multi-port exposure (HTTP/GRPC/Metrics)
- Explicit model control mode

### 3. Model Configurator (`create_configs.py`)

**Purpose**: Automatic generation of Triton configuration files for downloaded models

**Interface**:
- Input: Downloaded model directories in `/home/user/models`
- Output: Triton directory structure (`/models/{name}/1/`) with `config.pbtxt` files
- Dependencies: Model metadata parsing

**Key Features**:
- Automatic Triton directory structure creation
- `config.pbtxt` generation with `backend: vllm`
- Required `model_transaction_policy { decoupled: True }` for explicit control mode
- Model metadata extraction for configuration parameters

### 4. Memory Warmup System (`warmup.sh`)

**Purpose**: RAM pre-loading for optimal swap performance

**Interface**:
- Input: Model file paths
- Output: Memory-locked model files and completion sentinel
- Dependencies: `vmtouch`

**Key Features**:
- Daemon-mode memory locking
- Ulimit validation
- Persistent cache until reboot
- Completion signaling via `/tmp/warmup_complete` sentinel file

### 5. FastAPI Router (`router.py`)

**Purpose**: Intelligent request routing and system orchestration

**Interface**:
- Input: HTTP requests with authentication
- Output: JSON inference responses
- Dependencies: FastAPI, asyncio, tritonclient

**Key Components**:

#### Health Check System
- Startup coordination: verify warmup completion before accepting requests
- Sentinel file monitoring: check `/tmp/warmup_complete` existence
- vmtouch status validation: ensure RAM cache is active
- Ready state management: only return 200 OK on health endpoint when fully initialized

#### Authentication Middleware
- Header validation: `X-API-KEY: my-secret-key`
- Request rejection for invalid auth
- Security logging

#### Async Queue Manager
- Priority-based request queuing
- Current model preference
- FIFO within priority levels

#### Intelligent Scheduler
- Convoy scheduling: finish current model work first
- Swap triggering based on queue analysis
- Anti-thrashing protection: minimum 10-second dwell time (configurable)
- Idle timeout management (60-minute VRAM cleanup)

#### Triton Interface
- Model loading/unloading via management API
- Request forwarding to `/v2/models/{model}/generate`
- Response standardization

#### Observability Dashboard
- Real-time system stats at `/stats`
- GPU memory parsing from Triton metrics
- Queue depth monitoring

## Data Models

### Request Model
```python
class InferenceRequest:
    model: str
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.7
    timestamp: datetime
    priority: int  # 1 = current model, 2 = different model
```

### System State Model
```python
class SystemState:
    current_model: Optional[str]
    model_loaded_at: Optional[datetime]  # For anti-thrashing dwell time
    queue_depth: int
    gpu_memory_used: str
    last_activity: datetime
    models_available: List[str]
    warmup_complete: bool
    ready_for_requests: bool
```

### Triton Configuration Model
```python
class TritonConfig:
    name: str
    backend: str = "vllm"
    max_batch_size: int = 1
    model_transaction_policy: dict = {"decoupled": True}
    instance_group: List[dict]
    parameters: dict
```

### Response Model
```python
class InferenceResponse:
    text: str
    model: str
    tokens_generated: int
    processing_time: float
    queue_time: float
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Authentication Enforcement
*For any* HTTP request to the inference system, the request should be rejected with HTTP 401 status if it lacks the valid X-API-KEY header
**Validates: Requirements 4.1, 4.2**

### Property 2: Model Download Completeness
*For any* model download operation, all required safetensor files should be present in the target directory upon completion
**Validates: Requirements 1.1, 1.2, 1.3, 1.4**

### Property 3: Container Port Accessibility
*For any* successfully started Triton container, all three required ports (8000, 8001, 8002) should be accessible from the host system
**Validates: Requirements 2.4, 2.5, 2.6**

### Property 4: Memory Lock Persistence
*For any* safetensor file processed by the warmup system, the file should remain locked in RAM until system restart
**Validates: Requirements 3.1, 3.3**

### Property 5: Request Priority Ordering
*For any* set of queued requests, requests for the currently loaded model should be processed before requests for different models
**Validates: Requirements 5.1, 5.2**

### Property 6: Model Swap Sequence
*For any* model swap operation, the current model should be completely unloaded before the new model begins loading
**Validates: Requirements 5.3**

### Property 7: Stats Response Format
*For any* request to the /stats endpoint, the response should be valid JSON containing current_model, queue_depth, and gpu_memory fields
**Validates: Requirements 6.1, 6.2, 6.4**

### Property 8: Request Forwarding Consistency
*For any* authenticated inference request, the request should be forwarded to the correct Triton endpoint format `/v2/models/{model}/generate`
**Validates: Requirements 7.1**

### Property 9: Response Format Standardization
*For any* successful inference operation, the response should maintain consistent JSON structure regardless of the underlying model
**Validates: Requirements 7.2, 7.3**

### Property 10: Idle Timeout Behavior
*For any* system state where the queue remains empty for 60 minutes, the system should automatically unload models to free VRAM
**Validates: Requirements 5.4**

### Property 11: Triton Configuration Generation
*For any* downloaded model directory, the Model Configurator should generate a valid `config.pbtxt` file with `backend: vllm` and `model_transaction_policy { decoupled: True }`
**Validates: Requirements 2.7**

### Property 12: Health Check Coordination
*For any* Router startup sequence, the health endpoint should return 200 OK only after the warmup completion sentinel file exists
**Validates: Requirements 3.5**

### Property 13: Anti-Thrashing Dwell Time
*For any* loaded model, the system should prevent swapping for a minimum of 10 seconds after loading, even if the queue becomes empty
**Validates: Requirements 5.6**

## Error Handling

### Model Download Errors
- Network connectivity failures: Retry with exponential backoff
- Insufficient disk space: Clear error message with space requirements
- Invalid model identifiers: Validation before download attempt
- Integrity check failures: Re-download with verification

### Container Deployment Errors
- Docker daemon unavailable: Clear diagnostic message
- Port conflicts: Automatic port detection and suggestion
- NVIDIA runtime missing: Installation guidance
- Volume mount failures: Permission and path validation

### Memory Management Errors
- Ulimit restrictions: Diagnostic output with configuration guidance
- Insufficient RAM: Memory requirement calculation and reporting
- vmtouch failures: Fallback to standard file access

### Configuration Generation Errors
- Invalid model metadata: Fallback to default configuration templates
- Missing model files: Clear error messages with file requirements
- Permission issues: Directory creation guidance and validation
- Triton config validation: Syntax checking before deployment

### Startup Coordination Errors
- Warmup timeout: Configurable timeout with diagnostic information
- Sentinel file access: Permission and path validation
- vmtouch status check: Process monitoring and restart guidance
- Health check failures: Detailed component status reporting

### Runtime Errors
- Model loading failures: Graceful degradation with error reporting
- GPU memory exhaustion: Automatic model unloading
- Authentication failures: Security logging without credential exposure
- Queue overflow: Request rejection with retry guidance
- Anti-thrashing violations: Request queuing with dwell time enforcement

## Testing Strategy

### Unit Testing Approach
- **Model Configurator**: Test config.pbtxt generation, directory structure creation
- **Health Check System**: Test startup coordination, sentinel file monitoring
- **FastAPI Router**: Test authentication middleware, request validation, response formatting
- **Queue Manager**: Test priority ordering, request lifecycle management
- **Scheduler Logic**: Test swap triggering conditions, anti-thrashing dwell time, idle timeout behavior
- **Stats Collection**: Test metrics parsing, JSON response generation
- **Error Handlers**: Test various failure scenarios and recovery mechanisms

### Property-Based Testing Approach
Using **Hypothesis** for Python property-based testing:

- **Configuration Generation Properties**: Generate random model metadata, verify valid config.pbtxt output
- **Health Check Properties**: Generate various startup states, verify coordination behavior
- **Authentication Properties**: Generate random requests with/without valid headers
- **Queue Ordering Properties**: Generate random request sequences, verify priority handling
- **Model Swap Properties**: Generate various queue states, verify swap triggering logic and anti-thrashing
- **Response Format Properties**: Generate random inference results, verify JSON consistency
- **Memory Management Properties**: Generate various file sets, verify locking behavior

**Configuration**: Each property-based test will run a minimum of 100 iterations to ensure statistical confidence in correctness validation.

### Integration Testing
- **End-to-End Workflows**: Complete request lifecycle from authentication to response
- **Container Integration**: Verify Triton server communication and model management
- **Memory System Integration**: Test RAM cache effectiveness on swap performance
- **Monitoring Integration**: Verify metrics collection and dashboard accuracy

### Performance Testing
- **Swap Speed Validation**: Measure model swap times under various conditions
- **Queue Throughput**: Test system behavior under high request loads
- **Memory Efficiency**: Validate RAM usage patterns and VRAM optimization
- **Concurrent Request Handling**: Test system stability under parallel load