"""
Look-Ahead Loader Module

Implements background pre-loading of predicted next model while current model processes.
Analyzes queue depths to predict the next model and begins RAM pre-loading in advance.

Requirements: 7.1 - Analyze queue depths to predict next model while current processes
Requirements: 7.2 - Begin background RAM pre-loading for predicted model
Requirements: 7.3 - Have target model ready in RAM when swap occurs
Requirements: 7.4 - Abort unnecessary pre-load if prediction is wrong
Requirements: 7.5 - Fall back to synchronous pre-loading when disabled
"""

import asyncio
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline_scheduler import PipelineScheduler
    from .preload import PreLoadSystem

logger = logging.getLogger(__name__)


class LookAheadState(Enum):
    """Current state of the look-ahead loader."""
    IDLE = "idle"
    PREDICTING = "predicting"
    PRELOADING = "preloading"
    READY = "ready"
    ABORTED = "aborted"
    DISABLED = "disabled"


@dataclass
class LookAheadStatus:
    """Status information for the look-ahead loader."""
    state: LookAheadState
    current_target: Optional[str]
    prediction_correct: Optional[bool]
    preload_progress: float  # 0.0 to 1.0


class LookAheadLoader:
    """
    Look-ahead loader for background pre-loading of predicted next model.
    
    Key behaviors:
    - Analyzes queue depths to predict next model after current batch
    - Begins background RAM pre-loading for predicted model
    - Aborts pre-load if prediction changes
    - Provides wait_ready with timeout for synchronization
    
    Requirements: 7.1 - Analyze queue depths while current model processes
    Requirements: 7.2 - Begin background RAM pre-loading for predicted model
    Requirements: 7.3 - Have target model ready when swap occurs
    Requirements: 7.4 - Abort unnecessary pre-load if prediction wrong
    Requirements: 7.5 - Fall back to synchronous pre-loading when disabled
    """
    
    def __init__(
        self,
        scheduler: "PipelineScheduler",
        preload: "PreLoadSystem",
        enabled: bool = True
    ):
        """
        Initialize the look-ahead loader.
        
        Args:
            scheduler: Pipeline scheduler for queue depth analysis
            preload: Pre-load system for RAM loading
            enabled: Whether look-ahead is enabled (default True)
        """
        self._scheduler = scheduler
        self._preload = preload
        self._enabled = enabled
        
        self._state = LookAheadState.IDLE if enabled else LookAheadState.DISABLED
        self._current_target: Optional[str] = None
        self._preload_task: Optional[asyncio.Task] = None
        self._ready_event = asyncio.Event()
        self._abort_event = asyncio.Event()
        self._lock = asyncio.Lock()
        
        # Track prediction accuracy
        self._predictions_made = 0
        self._predictions_correct = 0

    @property
    def enabled(self) -> bool:
        """Check if look-ahead is enabled."""
        return self._enabled
    
    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Enable or disable look-ahead."""
        self._enabled = value
        if not value:
            self._state = LookAheadState.DISABLED
            # Abort any in-progress preload
            asyncio.create_task(self.abort_preload())
        elif self._state == LookAheadState.DISABLED:
            self._state = LookAheadState.IDLE
    
    @property
    def state(self) -> LookAheadState:
        """Get current look-ahead state."""
        return self._state
    
    @property
    def current_target(self) -> Optional[str]:
        """Get the current pre-load target model."""
        return self._current_target
    
    def predict_next(self) -> Optional[str]:
        """
        Analyze queue depths to predict the next model after current batch.
        
        Requirements: 7.1 - Analyze queue depths to predict next model
        
        The prediction logic:
        1. Get current queue depths from scheduler
        2. Exclude the current model (it's already loaded)
        3. Return the model with the longest queue
        
        Returns:
            Predicted next model name, or None if no prediction possible
        """
        if not self._enabled:
            return None
        
        current_model = self._scheduler.current_model
        queue_depths = self._scheduler.get_queue_depths()
        
        # Filter out current model and empty queues
        candidates = {
            model: depth
            for model, depth in queue_depths.items()
            if model != current_model and depth > 0
        }
        
        if not candidates:
            return None
        
        # Return model with longest queue
        predicted = max(candidates.keys(), key=lambda m: candidates[m])
        
        logger.debug(
            f"Look-ahead prediction: {predicted} "
            f"(queue depth: {candidates[predicted]}, "
            f"current: {current_model})"
        )
        return predicted
    
    async def start_background_preload(self, model: str) -> None:
        """
        Begin async pre-loading in background task.
        
        Requirements: 7.2 - Begin background RAM pre-loading for predicted model
        
        Args:
            model: Model name to pre-load
        """
        if not self._enabled:
            logger.debug("Look-ahead disabled, skipping background preload")
            return
        
        async with self._lock:
            # Abort any existing preload for a different model
            if self._current_target and self._current_target != model:
                await self._abort_current_preload()
            
            # Skip if already preloading this model
            if self._current_target == model and self._preload_task:
                if not self._preload_task.done():
                    logger.debug(f"Already preloading {model}")
                    return
            
            self._current_target = model
            self._state = LookAheadState.PRELOADING
            self._ready_event.clear()
            self._abort_event.clear()
            self._predictions_made += 1
            
            # Start background preload task
            self._preload_task = asyncio.create_task(
                self._do_background_preload(model)
            )
            logger.info(f"Started background pre-load for {model}")
    
    async def _do_background_preload(self, model: str) -> None:
        """
        Execute the background pre-load operation.
        
        Args:
            model: Model to pre-load
        """
        try:
            # Check if abort was requested
            if self._abort_event.is_set():
                logger.debug(f"Pre-load aborted before start: {model}")
                return
            
            # Perform the pre-load
            result = await self._preload.preload(model)
            
            # Check abort again after preload completes
            if self._abort_event.is_set():
                logger.debug(f"Pre-load completed but aborted: {model}")
                return
            
            if result.success:
                self._state = LookAheadState.READY
                self._ready_event.set()
                logger.info(f"Look-ahead pre-load ready: {model}")
            else:
                logger.warning(
                    f"Look-ahead pre-load failed for {model}: {result.error}"
                )
                self._state = LookAheadState.IDLE
                
        except asyncio.CancelledError:
            logger.debug(f"Background pre-load cancelled: {model}")
            self._state = LookAheadState.ABORTED
            raise
        except Exception as e:
            logger.error(f"Background pre-load error for {model}: {e}")
            self._state = LookAheadState.IDLE
    
    async def _abort_current_preload(self) -> None:
        """Abort the current pre-load operation."""
        if self._preload_task and not self._preload_task.done():
            self._abort_event.set()
            self._preload_task.cancel()
            try:
                await self._preload_task
            except asyncio.CancelledError:
                pass
        
        self._current_target = None
        self._state = LookAheadState.ABORTED
        self._ready_event.clear()
    
    async def abort_preload(self) -> None:
        """
        Cancel current background pre-load if prediction changed.
        
        Requirements: 7.4 - Abort unnecessary pre-load if prediction wrong
        """
        async with self._lock:
            if self._current_target:
                logger.info(f"Aborting pre-load for {self._current_target}")
                await self._abort_current_preload()
    
    async def wait_ready(self, model: str, timeout: float = 1_000_000_000.0) -> bool:
        """
        Wait for model to be ready in RAM.
        
        Requirements: 7.3 - Have target model ready when swap occurs
        
        Args:
            model: Model name to wait for
            timeout: Maximum time to wait in seconds
            
        Returns:
            True if model is ready, False if timeout or wrong model
        """
        # If look-ahead is disabled, fall back to synchronous preload
        if not self._enabled:
            logger.debug(f"Look-ahead disabled, falling back to sync preload: {model}")
            result = await self._preload.preload(model)
            return result.success
        
        # Check if we're preloading the right model
        if self._current_target != model:
            logger.debug(
                f"Look-ahead target mismatch: expected {model}, "
                f"have {self._current_target}"
            )
            # Start preload for correct model
            await self.start_background_preload(model)
        
        # Wait for ready event with timeout
        try:
            await asyncio.wait_for(
                self._ready_event.wait(),
                timeout=timeout
            )
            
            # Verify it's the right model
            if self._current_target == model and self._state == LookAheadState.READY:
                self._predictions_correct += 1
                logger.debug(f"Look-ahead ready for {model}")
                return True
            
            return False
            
        except asyncio.TimeoutError:
            logger.warning(
                f"Look-ahead timeout waiting for {model} "
                f"(timeout: {timeout}s)"
            )
            # Fall back to synchronous preload
            result = await self._preload.preload(model)
            return result.success

    def record_actual_next(self, actual_model: str) -> None:
        """
        Record the actual next model for prediction accuracy tracking.
        
        Args:
            actual_model: The model that was actually needed
        """
        if self._current_target == actual_model:
            logger.debug(f"Prediction correct: {actual_model}")
        else:
            logger.debug(
                f"Prediction incorrect: predicted {self._current_target}, "
                f"actual {actual_model}"
            )
    
    def get_status(self) -> LookAheadStatus:
        """
        Get current look-ahead status.
        
        Returns:
            LookAheadStatus with current state information
        """
        prediction_correct = None
        if self._predictions_made > 0:
            prediction_correct = self._predictions_correct / self._predictions_made
        
        preload_progress = 0.0
        if self._state == LookAheadState.READY:
            preload_progress = 1.0
        elif self._state == LookAheadState.PRELOADING:
            preload_progress = 0.5  # Approximate
        
        return LookAheadStatus(
            state=self._state,
            current_target=self._current_target,
            prediction_correct=prediction_correct,
            preload_progress=preload_progress
        )
    
    def get_prediction_accuracy(self) -> float:
        """
        Get the prediction accuracy rate.
        
        Returns:
            Accuracy as a float between 0.0 and 1.0, or 0.0 if no predictions
        """
        if self._predictions_made == 0:
            return 0.0
        return self._predictions_correct / self._predictions_made
    
    async def update_prediction(self) -> Optional[str]:
        """
        Update the prediction and start pre-loading if needed.
        
        This is a convenience method that combines predict_next and
        start_background_preload.
        
        Returns:
            The predicted model, or None if no prediction
        """
        predicted = self.predict_next()
        
        if predicted and predicted != self._current_target:
            # Prediction changed, start new preload
            await self.start_background_preload(predicted)
        
        return predicted
    
    def reset(self) -> None:
        """Reset the look-ahead loader state."""
        self._current_target = None
        self._state = LookAheadState.IDLE if self._enabled else LookAheadState.DISABLED
        self._ready_event.clear()
        self._abort_event.clear()
        self._predictions_made = 0
        self._predictions_correct = 0
        
        if self._preload_task and not self._preload_task.done():
            self._preload_task.cancel()
        self._preload_task = None


def create_lookahead_loader(
    scheduler: "PipelineScheduler",
    preload: "PreLoadSystem",
    enabled: bool = True
) -> LookAheadLoader:
    """
    Factory function to create a LookAheadLoader.
    
    Args:
        scheduler: Pipeline scheduler for queue analysis
        preload: Pre-load system for RAM loading
        enabled: Whether look-ahead is enabled
        
    Returns:
        Configured LookAheadLoader instance
    """
    return LookAheadLoader(scheduler=scheduler, preload=preload, enabled=enabled)
