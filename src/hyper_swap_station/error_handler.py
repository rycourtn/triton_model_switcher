"""
Comprehensive Error Handler for Hyper-Swap Local Inference Station

Implements model loading failure handling with graceful degradation,
GPU memory exhaustion recovery, and queue overflow handling with retry guidance.

Requirements: 7.4 - Return appropriate HTTP status codes with error details
Requirements: 7.5 - Maintain request order and provide reasonable response times
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional, Dict, Any, Callable, Awaitable, List

logger = logging.getLogger(__name__)


class RecoveryAction(Enum):
    """Actions that can be taken during error recovery."""
    RETRY = "retry"
    UNLOAD_MODEL = "unload_model"
    CLEAR_QUEUE = "clear_queue"
    GRACEFUL_DEGRADATION = "graceful_degradation"
    REJECT_REQUEST = "reject_request"


@dataclass
class ErrorContext:
    """Context information about an error occurrence."""
    error_type: str
    message: str
    model: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    details: Dict[str, Any] = field(default_factory=dict)
    recovery_attempted: bool = False
    recovery_action: Optional[RecoveryAction] = None


@dataclass
class RecoveryResult:
    """Result of a recovery attempt."""
    success: bool
    action_taken: RecoveryAction
    message: str
    retry_after: Optional[int] = None  # Seconds to wait before retry


class ErrorHandler:
    """
    Comprehensive error handler with recovery strategies.
    
    Implements:
    - Model loading failure handling with graceful degradation
    - GPU memory exhaustion recovery
    - Queue overflow handling with retry guidance
    
    Requirements: 7.4 - Return appropriate HTTP status codes with error details
    Requirements: 7.5 - Maintain request order and provide reasonable response times
    """
    
    def __init__(
        self,
        max_queue_size: int = 100,
        max_retries: int = 3,
        retry_delay_seconds: float = 1.0,
        memory_recovery_timeout: float = 1_000_000_000.0
    ):
        self._max_queue_size = max_queue_size
        self._max_retries = max_retries
        self._retry_delay = retry_delay_seconds
        self._memory_recovery_timeout = memory_recovery_timeout
        
        # Track recent errors for pattern detection
        self._recent_errors: List[ErrorContext] = []
        self._error_window_seconds = 60.0
        
        # Callbacks for recovery actions
        self._unload_model_callback: Optional[Callable[[], Awaitable[bool]]] = None
        self._get_queue_depth_callback: Optional[Callable[[], int]] = None
        self._clear_queue_callback: Optional[Callable[[], int]] = None
    
    def set_callbacks(
        self,
        unload_model: Optional[Callable[[], Awaitable[bool]]] = None,
        get_queue_depth: Optional[Callable[[], int]] = None,
        clear_queue: Optional[Callable[[], int]] = None
    ) -> None:
        """Set callbacks for recovery actions."""
        if unload_model:
            self._unload_model_callback = unload_model
        if get_queue_depth:
            self._get_queue_depth_callback = get_queue_depth
        if clear_queue:
            self._clear_queue_callback = clear_queue
    
    def _cleanup_old_errors(self) -> None:
        """Remove errors older than the error window."""
        cutoff = datetime.now() - timedelta(seconds=self._error_window_seconds)
        self._recent_errors = [
            e for e in self._recent_errors
            if e.timestamp > cutoff
        ]
    
    def _record_error(self, context: ErrorContext) -> None:
        """Record an error for pattern detection."""
        self._cleanup_old_errors()
        self._recent_errors.append(context)
    
    def _get_error_count(self, error_type: str) -> int:
        """Get count of recent errors of a specific type."""
        self._cleanup_old_errors()
        return sum(1 for e in self._recent_errors if e.error_type == error_type)
    
    async def handle_model_load_failure(
        self,
        model: str,
        error: Exception,
        request_id: Optional[str] = None
    ) -> RecoveryResult:
        """
        Handle model loading failures with graceful degradation.
        
        Strategy:
        1. Log the failure with details
        2. If repeated failures, enter graceful degradation mode
        3. Return appropriate error response with retry guidance
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        
        Args:
            model: Name of the model that failed to load
            error: The exception that occurred
            request_id: Optional request identifier
            
        Returns:
            RecoveryResult with action taken and retry guidance
        """
        context = ErrorContext(
            error_type="model_load_failure",
            message=str(error),
            model=model,
            request_id=request_id,
            details={"exception_type": type(error).__name__}
        )
        self._record_error(context)
        
        error_count = self._get_error_count("model_load_failure")
        
        logger.error(
            f"Model load failure for '{model}': {error} "
            f"(failure count in window: {error_count})"
        )
        
        # If we've had multiple failures, enter graceful degradation
        if error_count >= self._max_retries:
            logger.warning(
                f"Multiple model load failures detected ({error_count}). "
                "Entering graceful degradation mode."
            )
            return RecoveryResult(
                success=False,
                action_taken=RecoveryAction.GRACEFUL_DEGRADATION,
                message=f"Model '{model}' is temporarily unavailable due to repeated load failures. "
                        "The system is operating in degraded mode.",
                retry_after=60  # Suggest retry after 1 minute
            )
        
        # Single failure - suggest retry
        return RecoveryResult(
            success=False,
            action_taken=RecoveryAction.RETRY,
            message=f"Failed to load model '{model}': {error}. Please retry.",
            retry_after=int(self._retry_delay * (error_count + 1))
        )
    
    async def handle_gpu_memory_exhaustion(
        self,
        model: str,
        request_id: Optional[str] = None
    ) -> RecoveryResult:
        """
        Handle GPU memory exhaustion with automatic recovery.
        
        Strategy:
        1. Attempt to unload the current model to free VRAM
        2. Wait for memory to be released
        3. Return status with retry guidance
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        
        Args:
            model: Name of the model that caused the OOM
            request_id: Optional request identifier
            
        Returns:
            RecoveryResult with action taken and retry guidance
        """
        context = ErrorContext(
            error_type="gpu_memory_exhaustion",
            message="GPU memory exhausted",
            model=model,
            request_id=request_id
        )
        self._record_error(context)
        
        logger.error(f"GPU memory exhaustion detected for model '{model}'")
        
        # Attempt to unload the model to free VRAM
        if self._unload_model_callback:
            try:
                logger.info("Attempting to unload model to recover GPU memory...")
                success = await asyncio.wait_for(
                    self._unload_model_callback(),
                    timeout=self._memory_recovery_timeout
                )
                
                if success:
                    logger.info("Model unloaded successfully. GPU memory should be freed.")
                    context.recovery_attempted = True
                    context.recovery_action = RecoveryAction.UNLOAD_MODEL
                    
                    return RecoveryResult(
                        success=True,
                        action_taken=RecoveryAction.UNLOAD_MODEL,
                        message="GPU memory recovered by unloading model. "
                                "Please retry your request.",
                        retry_after=5
                    )
                else:
                    logger.warning("Model unload failed during memory recovery")
                    
            except asyncio.TimeoutError:
                logger.error(
                    f"Memory recovery timed out after {self._memory_recovery_timeout}s"
                )
            except Exception as e:
                logger.error(f"Error during memory recovery: {e}")
        
        # Recovery failed or not available
        return RecoveryResult(
            success=False,
            action_taken=RecoveryAction.GRACEFUL_DEGRADATION,
            message="GPU memory exhausted. The system is attempting recovery. "
                    "Please retry after the suggested delay.",
            retry_after=60
        )
    
    def check_queue_overflow(self, current_depth: Optional[int] = None) -> bool:
        """
        Check if the queue is at or over capacity.
        
        Args:
            current_depth: Current queue depth (uses callback if not provided)
            
        Returns:
            True if queue is overflowing
        """
        if current_depth is None:
            if self._get_queue_depth_callback:
                current_depth = self._get_queue_depth_callback()
            else:
                return False
        
        return current_depth >= self._max_queue_size
    
    def handle_queue_overflow(
        self,
        current_depth: int,
        request_id: Optional[str] = None
    ) -> RecoveryResult:
        """
        Handle queue overflow with retry guidance.
        
        Strategy:
        1. Reject the request with appropriate error
        2. Provide retry guidance based on queue depth
        3. Suggest rate limiting to the client
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        Requirements: 7.5 - Maintain request order and provide reasonable response times
        
        Args:
            current_depth: Current queue depth
            request_id: Optional request identifier
            
        Returns:
            RecoveryResult with rejection and retry guidance
        """
        context = ErrorContext(
            error_type="queue_overflow",
            message="Request queue is full",
            request_id=request_id,
            details={
                "current_depth": current_depth,
                "max_size": self._max_queue_size
            }
        )
        self._record_error(context)
        
        logger.warning(
            f"Queue overflow: {current_depth}/{self._max_queue_size} requests"
        )
        
        # Calculate retry delay based on queue depth
        # More requests = longer wait
        overflow_ratio = current_depth / self._max_queue_size
        base_retry = 30
        retry_after = int(base_retry * overflow_ratio)
        
        return RecoveryResult(
            success=False,
            action_taken=RecoveryAction.REJECT_REQUEST,
            message=f"Request queue is full ({current_depth}/{self._max_queue_size}). "
                    "Please reduce request rate and retry.",
            retry_after=retry_after
        )
    
    async def handle_inference_error(
        self,
        model: str,
        error: Exception,
        request_id: Optional[str] = None
    ) -> RecoveryResult:
        """
        Handle general inference errors.
        
        Analyzes the error to determine if it's recoverable and
        provides appropriate guidance.
        
        Args:
            model: Model that was being used
            error: The exception that occurred
            request_id: Optional request identifier
            
        Returns:
            RecoveryResult with action and guidance
        """
        error_msg = str(error).lower()
        
        # Check for GPU memory errors
        if any(term in error_msg for term in ["memory", "oom", "cuda", "out of memory"]):
            return await self.handle_gpu_memory_exhaustion(model, request_id)
        
        # Check for model loading errors
        if any(term in error_msg for term in ["load", "not found", "unavailable"]):
            return await self.handle_model_load_failure(model, error, request_id)
        
        # Generic inference error
        context = ErrorContext(
            error_type="inference_error",
            message=str(error),
            model=model,
            request_id=request_id,
            details={"exception_type": type(error).__name__}
        )
        self._record_error(context)
        
        logger.error(f"Inference error for model '{model}': {error}")
        
        return RecoveryResult(
            success=False,
            action_taken=RecoveryAction.RETRY,
            message=f"Inference failed: {error}. Please retry.",
            retry_after=5
        )
    
    def get_error_stats(self) -> Dict[str, Any]:
        """
        Get statistics about recent errors.
        
        Returns:
            Dictionary with error counts by type
        """
        self._cleanup_old_errors()
        
        stats: Dict[str, int] = {}
        for error in self._recent_errors:
            stats[error.error_type] = stats.get(error.error_type, 0) + 1
        
        return {
            "total_errors": len(self._recent_errors),
            "errors_by_type": stats,
            "window_seconds": self._error_window_seconds
        }


# Global error handler instance
error_handler = ErrorHandler()
