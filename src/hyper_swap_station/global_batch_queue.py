"""
Global Model-Centric Batch Queue

Implements a global queue that batches inference requests by model,
enabling efficient multi-job processing with minimal model swaps.

Instead of job-centric execution (swap per job), this enables:
- 100 jobs submit extraction requests → all queued by model
- Load Mistral once → process ALL Mistral requests → unload
- Load Llama once → process ALL Llama requests → unload
- Each job awaits its specific futures and proceeds when ready
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, Callable, Awaitable
from collections import defaultdict
import uuid

logger = logging.getLogger(__name__)


@dataclass
class InferenceTask:
    """
    A single inference task in the global queue.
    
    Attributes:
        task_id: Unique identifier for this task
        job_id: The pipeline job this task belongs to
        model: Target model name
        prompt: Input prompt for generation
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        created_at: When the task was created
        future: Asyncio future for the result
    """
    task_id: str
    job_id: str
    model: str
    prompt: str
    max_tokens: int = 500
    temperature: float = 0.7
    created_at: datetime = field(default_factory=datetime.now)
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_event_loop().create_future())
    
    def set_result(self, result: str) -> None:
        """Set the task result and complete the future."""
        if not self.future.done():
            self.future.set_result(result)
    
    def set_exception(self, exc: Exception) -> None:
        """Set an exception on the future."""
        if not self.future.done():
            self.future.set_exception(exc)


@dataclass 
class BatchStats:
    """Statistics about batch processing."""
    total_tasks_processed: int = 0
    total_batches_processed: int = 0
    model_load_count: int = 0
    tasks_by_model: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    def record_batch(self, model: str, task_count: int) -> None:
        """Record a completed batch."""
        self.total_tasks_processed += task_count
        self.total_batches_processed += 1
        self.tasks_by_model[model] += task_count


class GlobalBatchQueue:
    """
    Global queue that batches inference tasks by model.
    
    Key behaviors:
    - Tasks are grouped by model name
    - Scheduler picks model with most pending tasks (or round-robin)
    - All tasks for a model are drained before swapping
    - Each task has a future that jobs can await
    """
    
    def __init__(self):
        # Model -> list of pending tasks
        self._queues: Dict[str, list[InferenceTask]] = defaultdict(list)
        self._lock = asyncio.Lock()
        self._new_task_event = asyncio.Event()
        self._stats = BatchStats()
        self._task_counter = 0
    
    @property
    def stats(self) -> BatchStats:
        """Get queue statistics."""
        return self._stats
    
    def _generate_task_id(self) -> str:
        """Generate a unique task ID."""
        self._task_counter += 1
        return f"task-{self._task_counter}-{uuid.uuid4().hex[:8]}"
    
    async def submit(
        self,
        job_id: str,
        model: str,
        prompt: str,
        max_tokens: int = 500,
        temperature: float = 0.7
    ) -> InferenceTask:
        """
        Submit an inference task to the global queue.
        
        Args:
            job_id: The pipeline job this task belongs to
            model: Target model name
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            InferenceTask with a future to await
        """
        async with self._lock:
            task = InferenceTask(
                task_id=self._generate_task_id(),
                job_id=job_id,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            self._queues[model].append(task)
            self._new_task_event.set()
            
            logger.debug(
                f"Task {task.task_id} submitted for model '{model}' "
                f"(job={job_id}, queue_depth={len(self._queues[model])})"
            )
            
            return task
    
    async def submit_batch(
        self,
        job_id: str,
        requests: list[tuple[str, str, int, float]]
    ) -> list[InferenceTask]:
        """
        Submit multiple tasks at once.
        
        Args:
            job_id: The pipeline job these tasks belong to
            requests: List of (model, prompt, max_tokens, temperature) tuples
            
        Returns:
            List of InferenceTask objects with futures
        """
        tasks = []
        async with self._lock:
            for model, prompt, max_tokens, temperature in requests:
                task = InferenceTask(
                    task_id=self._generate_task_id(),
                    job_id=job_id,
                    model=model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                self._queues[model].append(task)
                tasks.append(task)
            
            self._new_task_event.set()
        
        logger.info(f"Batch of {len(tasks)} tasks submitted for job {job_id}")
        return tasks
    
    async def get_next_model(self) -> Optional[str]:
        """
        Get the model with the most pending tasks.
        
        Returns:
            Model name with most tasks, or None if queue is empty
        """
        async with self._lock:
            if not self._queues:
                return None
            
            # Find model with most pending tasks
            max_model = None
            max_count = 0
            
            for model, tasks in self._queues.items():
                if len(tasks) > max_count:
                    max_count = len(tasks)
                    max_model = model
            
            return max_model
    
    async def drain_model(self, model: str) -> list[InferenceTask]:
        """
        Remove and return all tasks for a specific model.
        
        Args:
            model: Model name to drain
            
        Returns:
            List of all pending tasks for that model
        """
        async with self._lock:
            tasks = self._queues.pop(model, [])
            logger.info(f"Drained {len(tasks)} tasks for model '{model}'")
            return tasks
    
    async def peek_model_tasks(self, model: str) -> list[InferenceTask]:
        """
        Get tasks for a model without removing them.
        
        Args:
            model: Model name to peek
            
        Returns:
            List of pending tasks (copy)
        """
        async with self._lock:
            return list(self._queues.get(model, []))
    
    def get_queue_depth(self) -> int:
        """Get total number of pending tasks across all models."""
        return sum(len(tasks) for tasks in self._queues.values())
    
    def get_queue_depth_by_model(self) -> Dict[str, int]:
        """Get queue depth broken down by model."""
        return {model: len(tasks) for model, tasks in self._queues.items()}
    
    def get_models_with_tasks(self) -> list[str]:
        """Get list of models that have pending tasks."""
        return [model for model, tasks in self._queues.items() if tasks]
    
    def is_empty(self) -> bool:
        """Check if all queues are empty."""
        return self.get_queue_depth() == 0
    
    async def wait_for_tasks(self, timeout: Optional[float] = None) -> bool:
        """
        Wait until new tasks are available.
        
        Args:
            timeout: Maximum seconds to wait
            
        Returns:
            True if tasks available, False if timeout
        """
        self._new_task_event.clear()
        
        if not self.is_empty():
            return True
        
        try:
            await asyncio.wait_for(self._new_task_event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False
    
    def clear(self) -> int:
        """
        Clear all pending tasks (cancels their futures).
        
        Returns:
            Number of tasks cleared
        """
        total = 0
        for model, tasks in self._queues.items():
            for task in tasks:
                if not task.future.done():
                    task.future.cancel()
            total += len(tasks)
        
        self._queues.clear()
        logger.info(f"Cleared {total} tasks from global queue")
        return total


# Global instance
global_batch_queue = GlobalBatchQueue()
