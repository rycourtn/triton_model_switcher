"""
Batch Scheduler for Model-Centric Execution

Processes the GlobalBatchQueue by:
1. Picking the model with the most pending tasks
2. Loading that model once
3. Draining ALL tasks for that model
4. Unloading and moving to the next model

This minimizes model swaps when multiple jobs are running concurrently.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional, Callable, Awaitable, Dict, Any

from .global_batch_queue import GlobalBatchQueue, InferenceTask, global_batch_queue

# Set up file logging for batch scheduler
batch_logger = logging.getLogger("batch_scheduler")
batch_logger.setLevel(logging.INFO)

# Add file handler if not already present
if not any(isinstance(h, logging.FileHandler) for h in batch_logger.handlers):
    file_handler = logging.FileHandler("batch_scheduler.log", mode="a")
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    ))
    batch_logger.addHandler(file_handler)

logger = logging.getLogger(__name__)


class BatchSchedulerState(Enum):
    """Current state of the batch scheduler."""
    IDLE = "idle"
    LOADING = "loading"
    PROCESSING = "processing"
    UNLOADING = "unloading"
    STOPPED = "stopped"


@dataclass
class BatchSchedulerConfig:
    """Configuration for the batch scheduler."""
    # How often to check for new tasks when idle
    poll_interval_seconds: float = 0.1
    # Maximum tasks to process in one batch (0 = unlimited)
    max_batch_size: int = 0
    # Timeout for individual inference calls
    inference_timeout_seconds: float = 120.0
    # Whether to process tasks sequentially or allow some parallelism
    sequential_processing: bool = True


class BatchScheduler:
    """
    Model-centric batch scheduler.
    
    Key behaviors:
    - Picks model with most pending tasks
    - Loads model once, processes ALL its tasks, then unloads
    - Minimizes model swaps across concurrent jobs
    - Each task's future is resolved when its inference completes
    """
    
    def __init__(
        self,
        queue: Optional[GlobalBatchQueue] = None,
        config: Optional[BatchSchedulerConfig] = None
    ):
        self._queue = queue or global_batch_queue
        self._config = config or BatchSchedulerConfig()
        self._state = BatchSchedulerState.IDLE
        self._current_model: Optional[str] = None
        self._lock = asyncio.Lock()
        
        # Callbacks for model operations
        self._load_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._unload_model_callback: Optional[Callable[[], Awaitable[bool]]] = None
        self._generate_callback: Optional[Callable[[str, str, int, float], Awaitable[str]]] = None
        
        # Background task
        self._scheduler_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        
        # Stats
        self._batches_processed = 0
        self._tasks_processed = 0
        self._model_loads = 0
    
    @property
    def state(self) -> BatchSchedulerState:
        """Get current scheduler state."""
        return self._state
    
    @property
    def current_model(self) -> Optional[str]:
        """Get currently loaded model."""
        return self._current_model
    
    @property
    def stats(self) -> Dict[str, Any]:
        """Get scheduler statistics."""
        return {
            "state": self._state.value,
            "current_model": self._current_model,
            "batches_processed": self._batches_processed,
            "tasks_processed": self._tasks_processed,
            "model_loads": self._model_loads,
            "queue_depth": self._queue.get_queue_depth(),
            "queue_by_model": self._queue.get_queue_depth_by_model()
        }
    
    def set_callbacks(
        self,
        load_model: Optional[Callable[[str], Awaitable[bool]]] = None,
        unload_model: Optional[Callable[[], Awaitable[bool]]] = None,
        generate: Optional[Callable[[str, str, int, float], Awaitable[str]]] = None
    ) -> None:
        """
        Set callbacks for model operations.
        
        Args:
            load_model: Async callback to load a model (model_name) -> success
            unload_model: Async callback to unload current model () -> success
            generate: Async callback to generate (model, prompt, max_tokens, temp) -> text
        """
        if load_model is not None:
            self._load_model_callback = load_model
        if unload_model is not None:
            self._unload_model_callback = unload_model
        if generate is not None:
            self._generate_callback = generate
    
    async def _load_model(self, model: str) -> bool:
        """Load a model into GPU."""
        if self._current_model == model:
            logger.debug(f"Model '{model}' already loaded")
            return True
        
        async with self._lock:
            self._state = BatchSchedulerState.LOADING
        
        try:
            # Unload current model first if one is loaded
            if self._current_model is not None:
                await self._unload_model()
            
            logger.info(f"Loading model '{model}'...")
            batch_logger.info(f"MODEL_LOAD_START: {model}")
            
            if self._load_model_callback:
                success = await self._load_model_callback(model)
                if not success:
                    logger.error(f"Failed to load model '{model}'")
                    batch_logger.error(f"MODEL_LOAD_FAILED: {model}")
                    return False
            
            self._current_model = model
            self._model_loads += 1
            logger.info(f"Model '{model}' loaded successfully")
            batch_logger.info(f"MODEL_LOAD_SUCCESS: {model} (total loads: {self._model_loads})")
            return True
            
        finally:
            async with self._lock:
                self._state = BatchSchedulerState.IDLE if self._current_model is None else BatchSchedulerState.PROCESSING
    
    async def _unload_model(self) -> bool:
        """Unload the current model."""
        if self._current_model is None:
            return True
        
        model = self._current_model
        
        async with self._lock:
            self._state = BatchSchedulerState.UNLOADING
        
        try:
            logger.info(f"Unloading model '{model}'...")
            batch_logger.info(f"MODEL_UNLOAD_START: {model}")
            
            if self._unload_model_callback:
                success = await self._unload_model_callback()
                if not success:
                    logger.error(f"Failed to unload model '{model}'")
                    batch_logger.error(f"MODEL_UNLOAD_FAILED: {model}")
                    return False
            
            self._current_model = None
            logger.info(f"Model '{model}' unloaded")
            batch_logger.info(f"MODEL_UNLOAD_SUCCESS: {model}")
            return True
            
        finally:
            async with self._lock:
                self._state = BatchSchedulerState.IDLE
    
    async def _process_task(self, task: InferenceTask) -> None:
        """Process a single inference task."""
        if not self._generate_callback:
            task.set_exception(RuntimeError("No generate callback configured"))
            return
        
        try:
            result = await asyncio.wait_for(
                self._generate_callback(
                    task.model,
                    task.prompt,
                    task.max_tokens,
                    task.temperature
                ),
                timeout=self._config.inference_timeout_seconds
            )
            task.set_result(result)
            self._tasks_processed += 1
            
        except asyncio.TimeoutError:
            logger.error(f"Task {task.task_id} timed out after {self._config.inference_timeout_seconds}s")
            task.set_exception(TimeoutError(f"Inference timed out after {self._config.inference_timeout_seconds}s"))
            
        except Exception as e:
            logger.error(f"Task {task.task_id} failed: {e}")
            task.set_exception(e)
    
    async def _process_batch(self, model: str, tasks: list[InferenceTask]) -> None:
        """Process a batch of tasks for a single model."""
        logger.info(f"Processing batch of {len(tasks)} tasks for model '{model}'")
        batch_logger.info(f"BATCH_START: model={model}, tasks={len(tasks)}")
        
        async with self._lock:
            self._state = BatchSchedulerState.PROCESSING
        
        try:
            if self._config.sequential_processing:
                # Process tasks one at a time (safer for single GPU)
                for i, task in enumerate(tasks):
                    if self._stop_event.is_set():
                        # Cancel remaining tasks
                        for remaining in tasks[i:]:
                            remaining.set_exception(RuntimeError("Scheduler stopped"))
                        break
                    await self._process_task(task)
            else:
                # Process tasks with some parallelism (use with caution)
                await asyncio.gather(
                    *[self._process_task(task) for task in tasks],
                    return_exceptions=True
                )
            
            self._batches_processed += 1
            self._queue.stats.record_batch(model, len(tasks))
            
            logger.info(f"Batch complete: {len(tasks)} tasks for model '{model}'")
            batch_logger.info(f"BATCH_COMPLETE: model={model}, tasks={len(tasks)}, total_batches={self._batches_processed}")
            
        finally:
            async with self._lock:
                self._state = BatchSchedulerState.IDLE
    
    async def schedule_iteration(self) -> bool:
        """
        Perform one iteration of the scheduling loop.
        
        Returns:
            True if work was done, False if idle
        """
        # Get the model with the most pending tasks
        next_model = await self._queue.get_next_model()
        
        if next_model is None:
            return False
        
        # Load the model
        if not await self._load_model(next_model):
            # Failed to load - mark all tasks as failed
            tasks = await self._queue.drain_model(next_model)
            for task in tasks:
                task.set_exception(RuntimeError(f"Failed to load model '{next_model}'"))
            return True
        
        # Drain and process all tasks for this model
        tasks = await self._queue.drain_model(next_model)
        
        if tasks:
            await self._process_batch(next_model, tasks)
        
        return True
    
    async def run(self) -> None:
        """Run the scheduler loop continuously."""
        logger.info("Batch scheduler started")
        batch_logger.info("SCHEDULER_START")
        self._stop_event.clear()
        
        while not self._stop_event.is_set():
            try:
                did_work = await self.schedule_iteration()
                
                if not did_work:
                    # No work to do, wait for new tasks
                    await self._queue.wait_for_tasks(timeout=self._config.poll_interval_seconds)
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Batch scheduler error: {e}")
                batch_logger.error(f"SCHEDULER_ERROR: {e}")
                await asyncio.sleep(1.0)
        
        # Cleanup: unload model on shutdown
        if self._current_model:
            await self._unload_model()
        
        logger.info("Batch scheduler stopped")
        batch_logger.info(f"SCHEDULER_STOP: batches={self._batches_processed}, tasks={self._tasks_processed}, model_loads={self._model_loads}")
    
    def start(self) -> asyncio.Task:
        """Start the scheduler as a background task."""
        if self._scheduler_task and not self._scheduler_task.done():
            logger.warning("Batch scheduler already running")
            return self._scheduler_task
        
        self._scheduler_task = asyncio.create_task(self.run())
        return self._scheduler_task
    
    def stop(self) -> None:
        """Stop the scheduler."""
        self._stop_event.set()
        self._state = BatchSchedulerState.STOPPED
        
        if self._scheduler_task:
            self._scheduler_task.cancel()
    
    async def process_now(self) -> None:
        """
        Process all pending tasks immediately (blocking).
        
        Useful for testing or when you want synchronous processing.
        """
        while not self._queue.is_empty():
            await self.schedule_iteration()


# Global instance
batch_scheduler = BatchScheduler()
