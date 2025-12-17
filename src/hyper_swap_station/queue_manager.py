"""
Async Queue Manager for Hyper-Swap Local Inference Station

Implements priority-based request queuing with current model preference
and FIFO ordering within priority levels.

Requirements: 5.1 - WHEN inference requests arrive, THE Queue_Manager SHALL 
prioritize requests matching the currently loaded model
Requirements: 5.5 - WHEN model operations complete, THE Queue_Manager SHALL 
process waiting requests in priority order
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Optional, List, Dict, Any
from collections import deque
import logging

logger = logging.getLogger(__name__)


class RequestPriority(IntEnum):
    """
    Priority levels for inference requests.
    Lower number = higher priority.
    
    Requirements: 5.1 - Requests matching currently loaded model get priority 1
    """
    CURRENT_MODEL = 1  # Requests for the currently loaded model
    DIFFERENT_MODEL = 2  # Requests requiring a model swap


@dataclass
class InferenceRequest:
    """
    Represents an inference request in the queue.
    
    Attributes:
        request_id: Unique identifier for the request
        model: Target model name for inference
        prompt: Input prompt for the model
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        timestamp: When the request was created
        priority: Computed priority based on current model state
    """
    request_id: str
    model: str
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.7
    timestamp: datetime = field(default_factory=datetime.now)
    priority: RequestPriority = RequestPriority.DIFFERENT_MODEL
    
    # Future to signal completion
    _completion_future: Optional[asyncio.Future] = field(default=None, repr=False)
    _result: Optional[Dict[str, Any]] = field(default=None, repr=False)


class AsyncQueueManager:
    """
    Priority-based async queue manager for inference requests.
    
    Implements:
    - Priority-based queuing (current model requests first)
    - FIFO ordering within each priority level
    - Current model preference logic
    
    Requirements: 5.1 - WHEN inference requests arrive, THE Queue_Manager SHALL 
    prioritize requests matching the currently loaded model
    Requirements: 5.5 - WHEN model operations complete, THE Queue_Manager SHALL 
    process waiting requests in priority order
    """
    
    def __init__(self):
        # Separate queues for each priority level (FIFO within each)
        self._queues: Dict[RequestPriority, deque[InferenceRequest]] = {
            RequestPriority.CURRENT_MODEL: deque(),
            RequestPriority.DIFFERENT_MODEL: deque(),
        }
        self._current_model: Optional[str] = None
        self._lock = asyncio.Lock()
        self._request_counter = 0
        
        # Event to signal when new requests are available
        self._new_request_event = asyncio.Event()
    
    @property
    def current_model(self) -> Optional[str]:
        """Get the currently loaded model name."""
        return self._current_model
    
    def set_current_model(self, model: Optional[str]) -> None:
        """
        Update the currently loaded model and re-prioritize queued requests.
        
        When the current model changes, requests need to be re-evaluated
        for their priority level.
        """
        old_model = self._current_model
        self._current_model = model
        
        if old_model != model:
            logger.info(f"Current model changed from '{old_model}' to '{model}'")
            self._reprioritize_requests()
    
    def _reprioritize_requests(self) -> None:
        """
        Re-evaluate and move requests between priority queues based on current model.
        
        Called when the current model changes to ensure proper prioritization.
        """
        # Collect all requests
        all_requests: List[InferenceRequest] = []
        for queue in self._queues.values():
            all_requests.extend(queue)
            queue.clear()
        
        # Re-assign priorities and re-queue
        for request in all_requests:
            request.priority = self._compute_priority(request.model)
            self._queues[request.priority].append(request)
        
        logger.debug(f"Re-prioritized {len(all_requests)} requests")
    
    def _compute_priority(self, model: str) -> RequestPriority:
        """
        Compute the priority for a request based on the target model.
        
        Requirements: 5.1 - Requests matching currently loaded model get higher priority
        """
        if self._current_model is not None and model == self._current_model:
            return RequestPriority.CURRENT_MODEL
        return RequestPriority.DIFFERENT_MODEL
    
    def _generate_request_id(self) -> str:
        """Generate a unique request ID."""
        self._request_counter += 1
        return f"req-{self._request_counter}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    
    async def enqueue(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7
    ) -> InferenceRequest:
        """
        Add a new inference request to the queue.
        
        The request is automatically assigned a priority based on whether
        it matches the currently loaded model.
        
        Args:
            model: Target model name
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            The created InferenceRequest with assigned priority
        """
        async with self._lock:
            priority = self._compute_priority(model)
            
            request = InferenceRequest(
                request_id=self._generate_request_id(),
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                priority=priority,
                _completion_future=asyncio.get_event_loop().create_future()
            )
            
            self._queues[priority].append(request)
            self._new_request_event.set()
            
            logger.info(
                f"Enqueued request {request.request_id} for model '{model}' "
                f"with priority {priority.name}"
            )
            
            return request
    
    async def dequeue(self) -> Optional[InferenceRequest]:
        """
        Remove and return the highest priority request from the queue.
        
        Processes requests in priority order (CURRENT_MODEL first),
        with FIFO ordering within each priority level.
        
        Requirements: 5.5 - Process waiting requests in priority order
        
        Returns:
            The next request to process, or None if queue is empty
        """
        async with self._lock:
            # Check queues in priority order (lower number = higher priority)
            for priority in sorted(RequestPriority):
                queue = self._queues[priority]
                if queue:
                    request = queue.popleft()
                    logger.info(
                        f"Dequeued request {request.request_id} for model '{request.model}' "
                        f"(priority: {priority.name})"
                    )
                    return request
            
            return None
    
    async def peek(self) -> Optional[InferenceRequest]:
        """
        Return the highest priority request without removing it.
        
        Returns:
            The next request that would be processed, or None if empty
        """
        async with self._lock:
            for priority in sorted(RequestPriority):
                queue = self._queues[priority]
                if queue:
                    return queue[0]
            return None
    
    def get_queue_depth(self) -> int:
        """
        Get the total number of requests across all priority queues.
        
        Returns:
            Total count of queued requests
        """
        return sum(len(q) for q in self._queues.values())
    
    def get_queue_depth_by_priority(self) -> Dict[str, int]:
        """
        Get queue depth broken down by priority level.
        
        Returns:
            Dictionary mapping priority names to counts
        """
        return {
            priority.name: len(queue)
            for priority, queue in self._queues.items()
        }
    
    def get_queue_depth_by_model(self) -> Dict[str, int]:
        """
        Get queue depth broken down by target model.
        
        Returns:
            Dictionary mapping model names to request counts
        """
        model_counts: Dict[str, int] = {}
        for queue in self._queues.values():
            for request in queue:
                model_counts[request.model] = model_counts.get(request.model, 0) + 1
        return model_counts
    
    def is_empty(self) -> bool:
        """Check if all queues are empty."""
        return self.get_queue_depth() == 0
    
    def has_requests_for_model(self, model: str) -> bool:
        """Check if there are any queued requests for a specific model."""
        for queue in self._queues.values():
            for request in queue:
                if request.model == model:
                    return True
        return False
    
    def get_next_model_needed(self) -> Optional[str]:
        """
        Get the model name needed for the next request in queue.
        
        Returns:
            Model name for the highest priority request, or None if empty
        """
        for priority in sorted(RequestPriority):
            queue = self._queues[priority]
            if queue:
                return queue[0].model
        return None
    
    async def wait_for_request(self, timeout: Optional[float] = None) -> bool:
        """
        Wait until a new request is available or timeout expires.
        
        Args:
            timeout: Maximum seconds to wait, or None for indefinite
            
        Returns:
            True if a request is available, False if timeout expired
        """
        self._new_request_event.clear()
        
        if not self.is_empty():
            return True
        
        try:
            await asyncio.wait_for(self._new_request_event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False
    
    def clear(self) -> int:
        """
        Clear all queued requests.
        
        Returns:
            Number of requests that were cleared
        """
        total = self.get_queue_depth()
        for queue in self._queues.values():
            queue.clear()
        logger.info(f"Cleared {total} requests from queue")
        return total


# Global queue manager instance
queue_manager = AsyncQueueManager()
