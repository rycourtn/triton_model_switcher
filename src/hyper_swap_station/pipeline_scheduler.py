"""
Pipeline Scheduler Module

Implements per-model queue management with longest-queue-wins selection
and configurable batch size processing for the ensemble document pipeline.

Requirements: 5.1 - Route requests to model-specific queues
Requirements: 5.2 - Select model with longest queue as winner
Requirements: 5.3 - Process configurable batch size before re-evaluating
Requirements: 5.4 - Immediately evaluate other queues when current empties
Requirements: 5.5 - Maintain current model loaded until idle timeout
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Awaitable, Optional, Any

logger = logging.getLogger(__name__)


class PipelineSchedulerState(Enum):
    """Current state of the pipeline scheduler."""
    IDLE = "idle"
    PROCESSING = "processing"
    SWAPPING = "swapping"
    STOPPED = "stopped"


@dataclass
class PipelineRequest:
    """
    Represents a request in the pipeline scheduler.
    
    Attributes:
        id: Unique identifier for the request
        model: Target model name for processing
        prompt: Input prompt for the model
        callback: Async callback to invoke with the result
        timestamp: When the request was created
    """
    id: str
    model: str
    prompt: str
    callback: Callable[[str], Awaitable[None]]
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class PipelineSchedulerConfig:
    """Configuration for the pipeline scheduler."""
    batch_size: int = 8
    idle_timeout_seconds: float = 1_000_000_000.0
    poll_interval_seconds: float = 0.1


class PipelineScheduler:
    """
    Pipeline scheduler with per-model queues and longest-queue-wins selection.
    
    Key behaviors:
    - Per-model queues for request routing
    - Longest-queue-wins model selection
    - Configurable batch size before re-evaluation
    - Immediate queue evaluation when current model queue empties
    
    Requirements: 5.1 - Route requests to model-specific queues
    Requirements: 5.2 - Select model with longest queue as winner
    Requirements: 5.3 - Process configurable batch size before re-evaluating
    Requirements: 5.4 - Immediately evaluate other queues when current empties
    Requirements: 5.5 - Maintain current model loaded until idle timeout
    """
    
    def __init__(
        self,
        models: list[str],
        batch_size: int = 8,
        config: Optional[PipelineSchedulerConfig] = None
    ):
        """
        Initialize the pipeline scheduler.
        
        Args:
            models: List of model names to create queues for
            batch_size: Number of requests to process before re-evaluating
            config: Optional configuration override
        """
        self._models = list(models)
        self._config = config or PipelineSchedulerConfig(batch_size=batch_size)
        
        # Per-model queues
        self._queues: dict[str, asyncio.Queue[PipelineRequest]] = {
            model: asyncio.Queue() for model in models
        }
        
        self._state = PipelineSchedulerState.IDLE
        self._current_model: Optional[str] = None
        self._current_batch_remaining: int = 0
        self._last_activity: datetime = datetime.now()
        self._request_counter: int = 0
        
        # Callbacks for model operations
        self._swap_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._process_request_callback: Optional[Callable[[PipelineRequest], Awaitable[str]]] = None
        
        # Background task management
        self._scheduler_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._lock = asyncio.Lock()
    
    @property
    def state(self) -> PipelineSchedulerState:
        """Get current scheduler state."""
        return self._state
    
    @property
    def current_model(self) -> Optional[str]:
        """Get the currently loaded model name."""
        return self._current_model
    
    @property
    def batch_size(self) -> int:
        """Get the configured batch size."""
        return self._config.batch_size
    
    @property
    def models(self) -> list[str]:
        """Get list of configured models."""
        return self._models.copy()
    
    def set_callbacks(
        self,
        swap_model: Optional[Callable[[str], Awaitable[bool]]] = None,
        process_request: Optional[Callable[[PipelineRequest], Awaitable[str]]] = None
    ) -> None:
        """
        Set callbacks for model operations.
        
        Args:
            swap_model: Callback to swap to a different model
            process_request: Callback to process a request
        """
        if swap_model is not None:
            self._swap_model_callback = swap_model
        if process_request is not None:
            self._process_request_callback = process_request
    
    def _generate_request_id(self) -> str:
        """Generate a unique request ID."""
        self._request_counter += 1
        return f"pipe-{self._request_counter}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    
    def enqueue(self, model: str, request: PipelineRequest) -> None:
        """
        Add request to model-specific queue.
        
        Requirements: 5.1 - Route requests to model-specific queues
        
        Args:
            model: Target model name
            request: The request to enqueue
            
        Raises:
            ValueError: If model is not configured
        """
        if model not in self._queues:
            raise ValueError(f"Unknown model: {model}. Available: {self._models}")
        
        self._queues[model].put_nowait(request)
        self._last_activity = datetime.now()
        
        logger.debug(
            f"Enqueued request {request.id} for model '{model}' "
            f"(queue depth: {self._queues[model].qsize()})"
        )
    
    async def enqueue_async(
        self,
        model: str,
        prompt: str,
        callback: Callable[[str], Awaitable[None]]
    ) -> PipelineRequest:
        """
        Create and enqueue a new request asynchronously.
        
        Args:
            model: Target model name
            prompt: Input prompt
            callback: Callback to invoke with result
            
        Returns:
            The created PipelineRequest
        """
        request = PipelineRequest(
            id=self._generate_request_id(),
            model=model,
            prompt=prompt,
            callback=callback
        )
        self.enqueue(model, request)
        return request
    
    def get_queue_depths(self) -> dict[str, int]:
        """
        Get the depth of each model queue.
        
        Returns:
            Dictionary mapping model names to queue depths
        """
        return {model: queue.qsize() for model, queue in self._queues.items()}
    
    def get_total_queue_depth(self) -> int:
        """Get total number of requests across all queues."""
        return sum(queue.qsize() for queue in self._queues.values())
    
    def is_empty(self) -> bool:
        """Check if all queues are empty."""
        return self.get_total_queue_depth() == 0
    
    def get_winner(self) -> Optional[str]:
        """
        Return model with longest queue, or None if all empty.
        
        Requirements: 5.2 - Select model with longest queue as winner
        
        Returns:
            Model name with longest queue, or None if all queues empty
        """
        if self.is_empty():
            return None
        
        depths = self.get_queue_depths()
        # Find model with maximum queue depth
        winner = max(depths.keys(), key=lambda m: depths[m])
        
        # Only return if queue is non-empty
        if depths[winner] > 0:
            return winner
        return None
    
    async def _swap_to_model(self, model: str) -> bool:
        """
        Swap to the specified model.
        
        Args:
            model: Target model name
            
        Returns:
            True if swap successful
        """
        if self._current_model == model:
            return True
        
        async with self._lock:
            self._state = PipelineSchedulerState.SWAPPING
        
        try:
            logger.info(f"Swapping from '{self._current_model}' to '{model}'")
            
            if self._swap_model_callback:
                success = await self._swap_model_callback(model)
                if not success:
                    logger.error(f"Failed to swap to model '{model}'")
                    return False
            
            self._current_model = model
            self._current_batch_remaining = self._config.batch_size
            logger.info(f"Swapped to model '{model}', batch size: {self._current_batch_remaining}")
            return True
            
        finally:
            async with self._lock:
                self._state = PipelineSchedulerState.PROCESSING if self._current_model else PipelineSchedulerState.IDLE
    
    async def _process_single_request(self, request: PipelineRequest) -> None:
        """
        Process a single request and invoke its callback.
        
        Args:
            request: The request to process
        """
        try:
            result = ""
            if self._process_request_callback:
                result = await self._process_request_callback(request)
            
            await request.callback(result)
            self._last_activity = datetime.now()
            
        except Exception as e:
            logger.error(f"Error processing request {request.id}: {e}")
            try:
                await request.callback(f"Error: {e}")
            except Exception as cb_error:
                logger.error(f"Callback error for request {request.id}: {cb_error}")
    
    async def _process_batch(self) -> int:
        """
        Process up to batch_size requests from current model queue.
        
        Requirements: 5.3 - Process configurable batch size before re-evaluating
        
        Returns:
            Number of requests processed
        """
        if self._current_model is None:
            return 0
        
        queue = self._queues.get(self._current_model)
        if queue is None or queue.empty():
            return 0
        
        processed = 0
        while processed < self._current_batch_remaining and not queue.empty():
            try:
                request = queue.get_nowait()
                await self._process_single_request(request)
                processed += 1
                self._current_batch_remaining -= 1
            except asyncio.QueueEmpty:
                break
        
        logger.debug(
            f"Processed {processed} requests for '{self._current_model}', "
            f"batch remaining: {self._current_batch_remaining}"
        )
        return processed
    
    def _should_reevaluate(self) -> bool:
        """
        Check if we should re-evaluate queue selection.
        
        Requirements: 5.3 - Re-evaluate after batch_size requests
        Requirements: 5.4 - Immediately evaluate when current queue empties
        
        Returns:
            True if re-evaluation is needed
        """
        # Re-evaluate if batch is complete
        if self._current_batch_remaining <= 0:
            return True
        
        # Re-evaluate if current model queue is empty
        if self._current_model:
            current_queue = self._queues.get(self._current_model)
            if current_queue and current_queue.empty():
                return True
        
        return False
    
    def _is_idle_timeout(self) -> bool:
        """
        Check if idle timeout has been reached.
        
        Requirements: 5.5 - Maintain current model until idle timeout
        
        Returns:
            True if idle timeout exceeded
        """
        if not self.is_empty():
            return False
        
        elapsed = (datetime.now() - self._last_activity).total_seconds()
        return elapsed >= self._config.idle_timeout_seconds
    
    async def schedule_iteration(self) -> None:
        """
        Perform one iteration of the scheduling loop.
        
        This implements the core scheduling logic:
        1. Check for idle timeout
        2. Re-evaluate winner if needed
        3. Swap model if winner changed
        4. Process batch from current model
        """
        # Check idle timeout
        if self._is_idle_timeout():
            logger.debug("Idle timeout reached, scheduler waiting for requests")
            self._current_model = None
            self._state = PipelineSchedulerState.IDLE
            return
        
        # Check if we need to re-evaluate
        if self._should_reevaluate() or self._current_model is None:
            winner = self.get_winner()
            
            if winner is None:
                # All queues empty
                return
            
            if winner != self._current_model:
                # Need to swap to new winner
                await self._swap_to_model(winner)
            else:
                # Same model, reset batch counter
                self._current_batch_remaining = self._config.batch_size
        
        # Process batch from current model
        if self._current_model:
            self._state = PipelineSchedulerState.PROCESSING
            await self._process_batch()
    
    async def run(self) -> None:
        """
        Run the scheduler loop continuously.
        
        This method runs until stop() is called.
        """
        logger.info("Pipeline scheduler started")
        self._stop_event.clear()
        
        while not self._stop_event.is_set():
            try:
                await self.schedule_iteration()
                await asyncio.sleep(self._config.poll_interval_seconds)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Pipeline scheduler error: {e}")
                await asyncio.sleep(1.0)
        
        logger.info("Pipeline scheduler stopped")
    
    def start(self) -> asyncio.Task:
        """
        Start the scheduler as a background task.
        
        Returns:
            The asyncio Task running the scheduler
        """
        if self._scheduler_task and not self._scheduler_task.done():
            logger.warning("Pipeline scheduler is already running")
            return self._scheduler_task
        
        self._scheduler_task = asyncio.create_task(self.run())
        return self._scheduler_task
    
    def stop(self) -> None:
        """Stop the scheduler."""
        self._stop_event.set()
        self._state = PipelineSchedulerState.STOPPED
        
        if self._scheduler_task:
            self._scheduler_task.cancel()
    
    def add_model(self, model: str) -> None:
        """
        Add a new model queue dynamically.
        
        Args:
            model: Model name to add
        """
        if model not in self._queues:
            self._queues[model] = asyncio.Queue()
            self._models.append(model)
            logger.info(f"Added model queue for '{model}'")
    
    def remove_model(self, model: str) -> bool:
        """
        Remove a model queue.
        
        Args:
            model: Model name to remove
            
        Returns:
            True if removed, False if not found
        """
        if model not in self._queues:
            return False
        
        # Don't remove if it's the current model
        if model == self._current_model:
            logger.warning(f"Cannot remove current model '{model}'")
            return False
        
        del self._queues[model]
        self._models.remove(model)
        logger.info(f"Removed model queue for '{model}'")
        return True
    
    def clear_queue(self, model: str) -> int:
        """
        Clear all requests from a model's queue.
        
        Args:
            model: Model name
            
        Returns:
            Number of requests cleared
        """
        if model not in self._queues:
            return 0
        
        queue = self._queues[model]
        count = 0
        while not queue.empty():
            try:
                queue.get_nowait()
                count += 1
            except asyncio.QueueEmpty:
                break
        
        logger.info(f"Cleared {count} requests from '{model}' queue")
        return count
    
    def clear_all_queues(self) -> int:
        """
        Clear all requests from all queues.
        
        Returns:
            Total number of requests cleared
        """
        total = 0
        for model in self._models:
            total += self.clear_queue(model)
        return total


def create_pipeline_scheduler(
    models: list[str],
    batch_size: int = 8
) -> PipelineScheduler:
    """
    Factory function to create a PipelineScheduler.
    
    Args:
        models: List of model names
        batch_size: Requests per batch before re-evaluation
        
    Returns:
        Configured PipelineScheduler instance
    """
    return PipelineScheduler(models=models, batch_size=batch_size)
