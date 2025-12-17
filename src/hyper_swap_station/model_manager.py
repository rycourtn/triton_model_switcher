"""
Model Manager for Hyper-Swap Local Inference Station

Integrates the Triton client with the scheduler to provide a unified
interface for model management and inference operations.

Requirements: 5.3 - Unload current model before loading new model
Requirements: 5.4 - Unload models after 60 minutes of inactivity
Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
Requirements: 7.2 - Return standard JSON responses without streaming
Requirements: 7.3 - Maintain response format consistency across different models
Requirements: 7.4 - Return appropriate HTTP status codes with error details
Requirements: 7.5 - Maintain request order and provide reasonable response times
"""

import asyncio
import logging
import time
from datetime import datetime
from typing import Optional, Dict, Any

from .queue_manager import InferenceRequest, queue_manager
from .scheduler import IntelligentScheduler, scheduler, SchedulerConfig
from .triton_client import (
    TritonClient,
    TritonClientConfig,
    InferenceResult,
    triton_client,
    ModelLoadError,
    ModelUnloadError,
    InferenceError,
)
from .stats_collector import StatsCollector, stats_collector
from .error_handler import ErrorHandler, error_handler, RecoveryAction

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Unified model management interface integrating Triton client and scheduler.
    
    Provides:
    - Model loading/unloading with proper sequencing
    - Inference request processing with queue integration
    - Idle timeout management for VRAM cleanup
    - Comprehensive error handling with recovery strategies
    
    Requirements: 5.3 - Unload current model before loading new model
    Requirements: 5.4 - Unload models after 60 minutes of inactivity
    Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
    Requirements: 7.4 - Return appropriate HTTP status codes with error details
    Requirements: 7.5 - Maintain request order and provide reasonable response times
    """
    
    # Configuration for queue overflow handling
    MAX_QUEUE_SIZE = 100
    
    def __init__(
        self,
        triton: Optional[TritonClient] = None,
        sched: Optional[IntelligentScheduler] = None,
        stats: Optional[StatsCollector] = None,
        err_handler: Optional[ErrorHandler] = None
    ):
        self._triton = triton or triton_client
        self._scheduler = sched or scheduler
        self._stats_collector = stats or stats_collector
        self._error_handler = err_handler or error_handler
        self._initialized = False
        self._lock = asyncio.Lock()
    
    @property
    def triton(self) -> TritonClient:
        """Get the Triton client instance."""
        return self._triton
    
    @property
    def scheduler(self) -> IntelligentScheduler:
        """Get the scheduler instance."""
        return self._scheduler
    
    @property
    def current_model(self) -> Optional[str]:
        """Get the currently loaded model name."""
        return self._scheduler.current_model
    
    async def initialize(self) -> None:
        """
        Initialize the model manager and wire up components.
        
        Sets up the Triton client, configures scheduler callbacks,
        and wires up error handler for recovery actions.
        """
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            # Initialize Triton client
            await self._triton.initialize()
            
            # Wire up scheduler callbacks to use Triton client
            self._scheduler.set_callbacks(
                load_model=self._load_model_callback,
                unload_model=self._unload_model_callback,
                process_request=self._process_request_callback
            )
            
            # Wire up error handler callbacks for recovery actions
            self._error_handler.set_callbacks(
                unload_model=self._unload_current_model_for_recovery,
                get_queue_depth=queue_manager.get_queue_depth,
                clear_queue=queue_manager.clear
            )
            
            self._initialized = True
            logger.info("Model manager initialized")
    
    async def _unload_current_model_for_recovery(self) -> bool:
        """
        Unload the current model for error recovery (e.g., GPU memory exhaustion).
        
        Returns:
            True if model was unloaded successfully
        """
        try:
            return await self._scheduler.unload_model()
        except Exception as e:
            logger.error(f"Failed to unload model for recovery: {e}")
            return False
    
    async def close(self) -> None:
        """Close the model manager and cleanup resources."""
        async with self._lock:
            self._scheduler.stop()
            await self._triton.close()
            self._initialized = False
            logger.info("Model manager closed")
    
    async def __aenter__(self) -> "ModelManager":
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
    
    async def _load_model_callback(self, model_name: str) -> bool:
        """
        Callback for scheduler to load a model via Triton.
        
        Args:
            model_name: Name of the model to load
            
        Returns:
            True if model was loaded successfully
        """
        try:
            await self._triton.load_model(model_name)
            return True
        except ModelLoadError as e:
            logger.error(f"Model load callback failed: {e}")
            return False
    
    async def _unload_model_callback(self, model_name: str) -> bool:
        """
        Callback for scheduler to unload a model via Triton.
        
        Requirements: 5.3 - Unload current model before loading new model
        
        Args:
            model_name: Name of the model to unload
            
        Returns:
            True if model was unloaded successfully
        """
        try:
            await self._triton.unload_model(model_name)
            return True
        except ModelUnloadError as e:
            logger.error(f"Model unload callback failed: {e}")
            return False
    
    async def _process_request_callback(self, request: InferenceRequest) -> Dict[str, Any]:
        """
        Callback for scheduler to process an inference request via Triton.
        
        Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
        Requirements: 7.2 - Return standard JSON responses without streaming
        Requirements: 7.3 - Maintain response format consistency across different models
        
        Args:
            request: The inference request to process
            
        Returns:
            Dictionary with inference results
        """
        # Calculate queue time
        queue_time = (datetime.now() - request.timestamp).total_seconds()
        
        try:
            result = await self._triton.generate(
                model=request.model,
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                request_id=request.request_id,
                queue_time=queue_time
            )
            
            # Complete the request's future if it exists
            if request._completion_future and not request._completion_future.done():
                request._completion_future.set_result(result.to_dict())
            
            return result.to_dict()
            
        except InferenceError as e:
            error_result = {
                "error": str(e),
                "request_id": request.request_id,
                "model": request.model
            }
            
            # Complete the request's future with error
            if request._completion_future and not request._completion_future.done():
                request._completion_future.set_exception(e)
            
            return error_result
    
    async def submit_request(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        wait_for_result: bool = True
    ) -> Dict[str, Any]:
        """
        Submit an inference request and optionally wait for the result.
        
        Includes queue overflow checking and comprehensive error handling.
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        Requirements: 7.5 - Maintain request order and provide reasonable response times
        
        Args:
            model: Target model name
            prompt: Input prompt for generation
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            wait_for_result: If True, wait for inference to complete
            
        Returns:
            Inference result dictionary
        """
        await self.initialize()
        
        # Check for queue overflow before accepting request
        current_depth = queue_manager.get_queue_depth()
        if self._error_handler.check_queue_overflow(current_depth):
            recovery = self._error_handler.handle_queue_overflow(current_depth)
            return {
                "error": recovery.message,
                "error_code": "QUEUE_OVERFLOW",
                "retry_after": recovery.retry_after,
                "queue_depth": current_depth,
                "max_queue_size": self.MAX_QUEUE_SIZE
            }
        
        # Enqueue the request
        request = await queue_manager.enqueue(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        if wait_for_result and request._completion_future:
            try:
                result = await request._completion_future
                return result
            except ModelLoadError as e:
                # Handle model loading failures with recovery
                recovery = await self._error_handler.handle_model_load_failure(
                    model=model,
                    error=e,
                    request_id=request.request_id
                )
                return {
                    "error": recovery.message,
                    "error_code": "MODEL_LOAD_FAILED",
                    "request_id": request.request_id,
                    "model": model,
                    "retry_after": recovery.retry_after,
                    "recovery_action": recovery.action_taken.value
                }
            except InferenceError as e:
                # Handle inference errors with potential recovery
                recovery = await self._error_handler.handle_inference_error(
                    model=model,
                    error=e,
                    request_id=request.request_id
                )
                error_code = "INFERENCE_ERROR"
                if recovery.action_taken == RecoveryAction.UNLOAD_MODEL:
                    error_code = "GPU_MEMORY_EXHAUSTED"
                return {
                    "error": recovery.message,
                    "error_code": error_code,
                    "request_id": request.request_id,
                    "model": model,
                    "retry_after": recovery.retry_after,
                    "recovery_action": recovery.action_taken.value
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "error_code": "INTERNAL_ERROR",
                    "request_id": request.request_id,
                    "model": model
                }
        
        return {
            "request_id": request.request_id,
            "model": model,
            "status": "queued"
        }
    
    async def get_system_stats(self) -> Dict[str, Any]:
        """
        Get current system statistics.
        
        Uses the StatsCollector to gather GPU metrics from Triton (port 8002),
        queue depth, and current model information.
        
        Also queries Triton directly for loaded models to detect models
        that were loaded outside of the scheduler.
        
        Requirements: 6.1 - Return current loaded model information
        Requirements: 6.2 - Report current queue depth as integer value
        Requirements: 6.3 - Parse Triton metrics from port 8002
        Requirements: 6.4 - Return data in JSON format with specified fields
        Requirements: 6.5 - Return partial data with error indicators on failure
        
        Returns:
            Dictionary with system stats including current model, queue depth, GPU memory
        """
        await self.initialize()
        
        # Get model timing info
        model_loaded_at = None
        last_request_at = None
        if self._scheduler.current_model_info:
            model_loaded_at = self._scheduler.current_model_info.loaded_at
            last_request_at = self._scheduler.current_model_info.last_request_at
        
        # Determine current model - check both scheduler and Triton directly
        current_model = self.current_model
        triton_loaded_models = []
        
        # If scheduler doesn't know about a model, check Triton directly
        if current_model is None:
            try:
                triton_loaded_models = await self._triton.get_loaded_models()
                if triton_loaded_models:
                    # Use the first loaded model as current
                    current_model = triton_loaded_models[0]
                    logger.info(f"Detected model loaded in Triton (not via scheduler): {current_model}")
            except Exception as e:
                logger.warning(f"Failed to query Triton for loaded models: {e}")
        
        # Use stats collector to gather all metrics
        system_stats = await self._stats_collector.collect_stats(
            current_model=current_model,
            queue_depth=queue_manager.get_queue_depth(),
            queue_by_model=queue_manager.get_queue_depth_by_model(),
            scheduler_state=self._scheduler.state.value,
            model_loaded_at=model_loaded_at,
            last_request_at=last_request_at,
        )
        
        # Add triton-loaded models info if different from scheduler
        stats_dict = system_stats.to_dict()
        if triton_loaded_models:
            stats_dict["triton_loaded_models"] = triton_loaded_models
        
        return stats_dict
    
    def start_scheduler(self) -> asyncio.Task:
        """
        Start the scheduler background task.
        
        Returns:
            The asyncio Task running the scheduler
        """
        return self._scheduler.start()
    
    def stop_scheduler(self) -> None:
        """Stop the scheduler."""
        self._scheduler.stop()


# Global model manager instance
model_manager = ModelManager()
