"""
Intelligent Scheduler for Hyper-Swap Local Inference Station

Implements convoy scheduling, swap triggering, and anti-thrashing protection.

Requirements: 5.1 - WHEN inference requests arrive, THE Queue_Manager SHALL 
prioritize requests matching the currently loaded model
Requirements: 5.2 - WHEN the queue for the current model is empty AND requests 
exist for a different model, THE Scheduler_System SHALL trigger model swap operations
Requirements: 5.6 - Anti-thrashing protection with configurable dwell time
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional, Callable, Awaitable, Dict, Any
import logging

from .queue_manager import AsyncQueueManager, InferenceRequest, queue_manager

logger = logging.getLogger(__name__)


class SchedulerState(Enum):
    """Current state of the scheduler."""
    IDLE = "idle"  # No model loaded, waiting for requests
    PROCESSING = "processing"  # Actively processing requests
    SWAPPING = "swapping"  # Model swap in progress
    STOPPED = "stopped"  # Scheduler is stopped


@dataclass
class SchedulerConfig:
    """Configuration for the intelligent scheduler."""
    # Anti-thrashing: minimum time a model must stay loaded before swapping
    dwell_time_seconds: float = 0.0
    # Idle timeout: unload model after this many seconds of inactivity
    idle_timeout_seconds: float = 3600.0  # 60 minutes
    # How often to check for scheduling decisions
    poll_interval_seconds: float = 0.1


@dataclass
class ModelLoadInfo:
    """Tracks information about the currently loaded model."""
    model_name: str
    loaded_at: datetime = field(default_factory=datetime.now)
    last_request_at: datetime = field(default_factory=datetime.now)
    
    def time_since_load(self) -> timedelta:
        """Get time elapsed since model was loaded."""
        return datetime.now() - self.loaded_at
    
    def time_since_last_request(self) -> timedelta:
        """Get time elapsed since last request was processed."""
        return datetime.now() - self.last_request_at
    
    def can_swap(self, dwell_time_seconds: float) -> bool:
        """
        Check if the model has been loaded long enough to allow swapping.
        
        Requirements: 5.6 - Anti-thrashing protection with configurable dwell time
        """
        return self.time_since_load().total_seconds() >= dwell_time_seconds


class IntelligentScheduler:
    """
    Intelligent scheduler implementing convoy scheduling and anti-thrashing.
    
    Key behaviors:
    - Convoy scheduling: finish all requests for current model before swapping
    - Swap triggering: swap when current model queue is empty but other requests exist
    - Anti-thrashing: enforce minimum dwell time before allowing model swaps
    - Idle timeout: unload models after extended inactivity
    
    Requirements: 5.1 - Prioritize requests matching currently loaded model
    Requirements: 5.2 - Trigger swap when current model queue empty and other requests exist
    Requirements: 5.6 - Anti-thrashing protection with configurable dwell time
    """
    
    def __init__(
        self,
        queue: Optional[AsyncQueueManager] = None,
        config: Optional[SchedulerConfig] = None
    ):
        self._queue = queue or queue_manager
        self._config = config or SchedulerConfig()
        self._state = SchedulerState.IDLE
        self._current_model_info: Optional[ModelLoadInfo] = None
        self._lock = asyncio.Lock()
        
        # Callbacks for model operations (to be set by the Triton interface)
        self._load_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._unload_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._process_request_callback: Optional[Callable[[InferenceRequest], Awaitable[Dict[str, Any]]]] = None
        
        # Background task handle
        self._scheduler_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
    
    @property
    def state(self) -> SchedulerState:
        """Get current scheduler state."""
        return self._state
    
    @property
    def current_model(self) -> Optional[str]:
        """Get the currently loaded model name."""
        if self._current_model_info:
            return self._current_model_info.model_name
        return None
    
    @property
    def current_model_info(self) -> Optional[ModelLoadInfo]:
        """Get detailed info about the currently loaded model."""
        return self._current_model_info
    
    @property
    def config(self) -> SchedulerConfig:
        """Get scheduler configuration."""
        return self._config
    
    def set_callbacks(
        self,
        load_model: Optional[Callable[[str], Awaitable[bool]]] = None,
        unload_model: Optional[Callable[[str], Awaitable[bool]]] = None,
        process_request: Optional[Callable[[InferenceRequest], Awaitable[Dict[str, Any]]]] = None
    ) -> None:
        """Set callbacks for model operations."""
        if load_model:
            self._load_model_callback = load_model
        if unload_model:
            self._unload_model_callback = unload_model
        if process_request:
            self._process_request_callback = process_request
    
    def should_swap_model(self) -> tuple[bool, Optional[str]]:
        """
        Determine if a model swap should be triggered.
        
        Convoy scheduling logic:
        1. If no model is loaded and requests exist, load the needed model
        2. If current model has no pending requests but other models do, consider swap
        3. Respect anti-thrashing dwell time before allowing swaps
        
        Requirements: 5.2 - Trigger swap when current model queue empty and other requests exist
        Requirements: 5.6 - Anti-thrashing protection
        
        Returns:
            Tuple of (should_swap, target_model_name)
        """
        # If queue is empty, no swap needed
        if self._queue.is_empty():
            return False, None
        
        next_model = self._queue.get_next_model_needed()
        
        # If no model is loaded, we need to load one
        if self._current_model_info is None:
            return True, next_model
        
        current_model = self._current_model_info.model_name
        
        # If the next request is for the current model, no swap needed
        if next_model == current_model:
            return False, None
        
        # Check if there are still requests for the current model
        if self._queue.has_requests_for_model(current_model):
            # Convoy scheduling: finish current model work first
            return False, None
        
        # Current model queue is empty, but other requests exist
        # Check anti-thrashing dwell time
        if not self._current_model_info.can_swap(self._config.dwell_time_seconds):
            remaining = self._config.dwell_time_seconds - self._current_model_info.time_since_load().total_seconds()
            logger.debug(
                f"Anti-thrashing: model '{current_model}' must wait {remaining:.1f}s before swap"
            )
            return False, None
        
        # All conditions met for swap
        logger.info(
            f"Swap triggered: current model '{current_model}' has no pending requests, "
            f"next model '{next_model}' has requests waiting"
        )
        return True, next_model
    
    def should_unload_for_idle(self) -> bool:
        """
        Check if the current model should be unloaded due to idle timeout.
        
        Requirements: 5.4 - Unload models after 60 minutes of inactivity
        
        Returns:
            True if model should be unloaded due to idle timeout
        """
        if self._current_model_info is None:
            return False
        
        if not self._queue.is_empty():
            return False
        
        idle_seconds = self._current_model_info.time_since_last_request().total_seconds()
        return idle_seconds >= self._config.idle_timeout_seconds
    
    async def load_model(self, model_name: str) -> bool:
        """
        Load a model into GPU VRAM.
        
        Args:
            model_name: Name of the model to load
            
        Returns:
            True if model was loaded successfully
        """
        async with self._lock:
            if self._state == SchedulerState.SWAPPING:
                logger.warning("Cannot load model: swap already in progress")
                return False
            
            old_state = self._state
            self._state = SchedulerState.SWAPPING
        
        try:
            logger.info(f"Loading model '{model_name}'...")
            
            if self._load_model_callback:
                success = await self._load_model_callback(model_name)
                if not success:
                    logger.error(f"Failed to load model '{model_name}'")
                    return False
            
            # Update model info and queue state
            self._current_model_info = ModelLoadInfo(model_name=model_name)
            self._queue.set_current_model(model_name)
            
            logger.info(f"Model '{model_name}' loaded successfully")
            return True
            
        finally:
            async with self._lock:
                self._state = SchedulerState.PROCESSING if self._current_model_info else SchedulerState.IDLE
    
    async def unload_model(self) -> bool:
        """
        Unload the current model from GPU VRAM.
        
        Requirements: 5.3 - Unload current model before loading new model
        
        Returns:
            True if model was unloaded successfully
        """
        if self._current_model_info is None:
            return True  # No model to unload
        
        async with self._lock:
            if self._state == SchedulerState.SWAPPING:
                logger.warning("Cannot unload model: swap already in progress")
                return False
            
            self._state = SchedulerState.SWAPPING
        
        model_name = self._current_model_info.model_name
        
        try:
            logger.info(f"Unloading model '{model_name}'...")
            
            if self._unload_model_callback:
                success = await self._unload_model_callback(model_name)
                if not success:
                    logger.error(f"Failed to unload model '{model_name}'")
                    return False
            
            self._current_model_info = None
            self._queue.set_current_model(None)
            
            logger.info(f"Model '{model_name}' unloaded successfully")
            return True
            
        finally:
            async with self._lock:
                self._state = SchedulerState.IDLE
    
    async def swap_model(self, target_model: str) -> bool:
        """
        Perform a model swap: unload current model and load target model.
        
        Requirements: 5.3 - Unload current model before loading new model
        
        Args:
            target_model: Name of the model to swap to
            
        Returns:
            True if swap completed successfully
        """
        current = self.current_model
        
        if current == target_model:
            logger.debug(f"Model '{target_model}' is already loaded")
            return True
        
        logger.info(f"Swapping model from '{current}' to '{target_model}'")
        
        # Unload current model first
        if current is not None:
            if not await self.unload_model():
                return False
        
        # Load new model
        return await self.load_model(target_model)
    
    async def process_next_request(self) -> Optional[Dict[str, Any]]:
        """
        Process the next request in the queue.
        
        Returns:
            Result of processing, or None if no request was processed
        """
        request = await self._queue.dequeue()
        if request is None:
            return None
        
        # Update last request time
        if self._current_model_info:
            self._current_model_info.last_request_at = datetime.now()
        
        if self._process_request_callback:
            try:
                result = await self._process_request_callback(request)
                return result
            except Exception as e:
                logger.error(f"Error processing request {request.request_id}: {e}")
                return {"error": str(e), "request_id": request.request_id}
        
        # No callback set, return placeholder
        return {
            "request_id": request.request_id,
            "model": request.model,
            "status": "processed"
        }
    
    async def schedule_iteration(self) -> None:
        """
        Perform one iteration of the scheduling loop.
        
        This is the core scheduling logic that:
        1. Checks for idle timeout
        2. Determines if a model swap is needed
        3. Processes the next request if possible
        """
        # Check for idle timeout
        if self.should_unload_for_idle():
            logger.info("Idle timeout reached, unloading model to free VRAM")
            await self.unload_model()
            return
        
        # Check if we need to swap models
        should_swap, target_model = self.should_swap_model()
        if should_swap and target_model:
            await self.swap_model(target_model)
        
        # Process next request if we have a model loaded and matching requests
        if self._current_model_info and not self._queue.is_empty():
            next_model = self._queue.get_next_model_needed()
            if next_model == self._current_model_info.model_name:
                await self.process_next_request()
    
    async def run(self) -> None:
        """
        Run the scheduler loop continuously.
        
        This method runs until stop() is called.
        """
        logger.info("Scheduler started")
        self._stop_event.clear()
        
        while not self._stop_event.is_set():
            try:
                await self.schedule_iteration()
                await asyncio.sleep(self._config.poll_interval_seconds)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scheduler error: {e}")
                await asyncio.sleep(1.0)  # Back off on errors
        
        logger.info("Scheduler stopped")
    
    def start(self) -> asyncio.Task:
        """
        Start the scheduler as a background task.
        
        Returns:
            The asyncio Task running the scheduler
        """
        if self._scheduler_task and not self._scheduler_task.done():
            logger.warning("Scheduler is already running")
            return self._scheduler_task
        
        self._scheduler_task = asyncio.create_task(self.run())
        return self._scheduler_task
    
    def stop(self) -> None:
        """Stop the scheduler."""
        self._stop_event.set()
        self._state = SchedulerState.STOPPED
        
        if self._scheduler_task:
            self._scheduler_task.cancel()


# Global scheduler instance
scheduler = IntelligentScheduler()
