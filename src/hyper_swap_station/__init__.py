"""
Hyper-Swap Local Inference Station

A high-performance local AI inference system designed for Linux workstations
with NVIDIA RTX 5090 GPUs. Enables rapid model swapping and efficient resource
utilization through intelligent scheduling, memory management, and containerized
deployment using Triton Inference Server with vLLM backend.
"""

__version__ = "0.1.0"

from .queue_manager import (
    AsyncQueueManager,
    InferenceRequest,
    RequestPriority,
    queue_manager,
)
from .scheduler import (
    IntelligentScheduler,
    SchedulerConfig,
    SchedulerState,
    ModelLoadInfo,
    scheduler,
)
from .triton_client import (
    TritonClient,
    TritonClientConfig,
    TritonClientError,
    ModelLoadError,
    ModelUnloadError,
    InferenceError,
    InferenceResult,
    ModelStatus,
    triton_client,
)
from .model_manager import (
    ModelManager,
    model_manager,
)
from .stats_collector import (
    StatsCollector,
    SystemStats,
    TritonMetrics,
    GPUMemoryStats,
    InferenceStats,
    stats_collector,
)
from .response_handler import (
    ResponseHandler,
    StandardResponse,
    InferenceResponseData,
    ErrorDetail,
    ErrorCode,
    InferenceException,
    ModelLoadException,
    GPUMemoryException,
    QueueOverflowException,
    response_handler,
)
from .error_handler import (
    ErrorHandler,
    ErrorContext,
    RecoveryAction,
    RecoveryResult,
    error_handler,
)
from .chunker import (
    Chunker,
    Chunk,
)
from .prompt_cache import (
    SystemPromptCache,
    CacheStats,
    CacheEntry,
    prompt_cache,
)
from .priority_vote import (
    PriorityVoteSystem,
    RankedItem,
    RankedList,
    create_priority_vote_system,
)

__all__ = [
    "AsyncQueueManager",
    "InferenceRequest",
    "RequestPriority",
    "queue_manager",
    "IntelligentScheduler",
    "SchedulerConfig",
    "SchedulerState",
    "ModelLoadInfo",
    "scheduler",
    "TritonClient",
    "TritonClientConfig",
    "TritonClientError",
    "ModelLoadError",
    "ModelUnloadError",
    "InferenceError",
    "InferenceResult",
    "ModelStatus",
    "triton_client",
    "ModelManager",
    "model_manager",
    "StatsCollector",
    "SystemStats",
    "TritonMetrics",
    "GPUMemoryStats",
    "InferenceStats",
    "stats_collector",
    "ResponseHandler",
    "StandardResponse",
    "InferenceResponseData",
    "ErrorDetail",
    "ErrorCode",
    "InferenceException",
    "ModelLoadException",
    "GPUMemoryException",
    "QueueOverflowException",
    "response_handler",
    "ErrorHandler",
    "ErrorContext",
    "RecoveryAction",
    "RecoveryResult",
    "error_handler",
    "Chunker",
    "Chunk",
    "SystemPromptCache",
    "CacheStats",
    "CacheEntry",
    "prompt_cache",
    "PriorityVoteSystem",
    "RankedItem",
    "RankedList",
    "create_priority_vote_system",
]
