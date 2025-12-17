"""
Tests for the Comprehensive Error Handler.

Requirements: 7.4 - Return appropriate HTTP status codes with error details
Requirements: 7.5 - Maintain request order and provide reasonable response times
"""

import pytest
import asyncio
from datetime import datetime, timedelta

from hyper_swap_station.error_handler import (
    ErrorHandler,
    ErrorContext,
    RecoveryAction,
    RecoveryResult,
)


class TestErrorContext:
    """Tests for ErrorContext dataclass."""
    
    def test_error_context_creation(self):
        """Test ErrorContext is created with correct defaults."""
        context = ErrorContext(
            error_type="test_error",
            message="Test message",
            model="llama"
        )
        
        assert context.error_type == "test_error"
        assert context.message == "Test message"
        assert context.model == "llama"
        assert context.recovery_attempted is False
        assert context.timestamp is not None


class TestRecoveryResult:
    """Tests for RecoveryResult dataclass."""
    
    def test_recovery_result_creation(self):
        """Test RecoveryResult is created correctly."""
        result = RecoveryResult(
            success=True,
            action_taken=RecoveryAction.RETRY,
            message="Please retry",
            retry_after=5
        )
        
        assert result.success is True
        assert result.action_taken == RecoveryAction.RETRY
        assert result.retry_after == 5


class TestErrorHandlerModelLoadFailure:
    """Tests for model load failure handling."""
    
    @pytest.mark.asyncio
    async def test_single_failure_suggests_retry(self):
        """
        Test that a single model load failure suggests retry.
        
        Requirements: 7.4 - Return appropriate error details
        """
        handler = ErrorHandler(max_retries=3)
        
        result = await handler.handle_model_load_failure(
            model="llama",
            error=Exception("Connection timeout"),
            request_id="req-001"
        )
        
        assert result.success is False
        assert result.action_taken == RecoveryAction.RETRY
        assert result.retry_after is not None
        assert "retry" in result.message.lower()
    
    @pytest.mark.asyncio
    async def test_repeated_failures_trigger_degradation(self):
        """
        Test that repeated failures trigger graceful degradation.
        
        Requirements: 7.4 - Handle errors with graceful degradation
        """
        handler = ErrorHandler(max_retries=2)
        
        # Simulate multiple failures
        for i in range(3):
            result = await handler.handle_model_load_failure(
                model="llama",
                error=Exception("Connection timeout"),
                request_id=f"req-{i}"
            )
        
        # After max_retries, should enter degradation mode
        assert result.action_taken == RecoveryAction.GRACEFUL_DEGRADATION
        assert result.retry_after >= 60  # Longer retry for degradation


class TestErrorHandlerGPUMemory:
    """Tests for GPU memory exhaustion handling."""
    
    @pytest.mark.asyncio
    async def test_gpu_memory_recovery_without_callback(self):
        """Test GPU memory handling when no unload callback is set."""
        handler = ErrorHandler()
        
        result = await handler.handle_gpu_memory_exhaustion(
            model="llama",
            request_id="req-001"
        )
        
        assert result.success is False
        assert result.action_taken == RecoveryAction.GRACEFUL_DEGRADATION
        assert result.retry_after is not None
    
    @pytest.mark.asyncio
    async def test_gpu_memory_recovery_with_successful_unload(self):
        """
        Test GPU memory recovery when model unload succeeds.
        
        Requirements: 7.4 - Implement GPU memory exhaustion recovery
        """
        handler = ErrorHandler()
        
        # Set up successful unload callback
        async def mock_unload():
            return True
        
        handler.set_callbacks(unload_model=mock_unload)
        
        result = await handler.handle_gpu_memory_exhaustion(
            model="llama",
            request_id="req-001"
        )
        
        assert result.success is True
        assert result.action_taken == RecoveryAction.UNLOAD_MODEL
        assert result.retry_after == 5  # Short retry after successful recovery
    
    @pytest.mark.asyncio
    async def test_gpu_memory_recovery_with_failed_unload(self):
        """Test GPU memory handling when model unload fails."""
        handler = ErrorHandler()
        
        # Set up failing unload callback
        async def mock_unload():
            return False
        
        handler.set_callbacks(unload_model=mock_unload)
        
        result = await handler.handle_gpu_memory_exhaustion(
            model="llama",
            request_id="req-001"
        )
        
        assert result.success is False
        assert result.action_taken == RecoveryAction.GRACEFUL_DEGRADATION


class TestErrorHandlerQueueOverflow:
    """Tests for queue overflow handling."""
    
    def test_queue_overflow_detection(self):
        """Test queue overflow is detected correctly."""
        handler = ErrorHandler(max_queue_size=100)
        
        assert handler.check_queue_overflow(99) is False
        assert handler.check_queue_overflow(100) is True
        assert handler.check_queue_overflow(150) is True
    
    def test_queue_overflow_with_callback(self):
        """Test queue overflow detection using callback."""
        handler = ErrorHandler(max_queue_size=50)
        handler.set_callbacks(get_queue_depth=lambda: 60)
        
        assert handler.check_queue_overflow() is True
    
    def test_queue_overflow_handling_provides_retry_guidance(self):
        """
        Test queue overflow provides retry guidance.
        
        Requirements: 7.4, 7.5 - Queue overflow with retry guidance
        """
        handler = ErrorHandler(max_queue_size=100)
        
        result = handler.handle_queue_overflow(
            current_depth=100,
            request_id="req-001"
        )
        
        assert result.success is False
        assert result.action_taken == RecoveryAction.REJECT_REQUEST
        assert result.retry_after is not None
        assert result.retry_after > 0
        assert "queue" in result.message.lower()
    
    def test_queue_overflow_retry_scales_with_depth(self):
        """Test retry delay scales with queue depth."""
        handler = ErrorHandler(max_queue_size=100)
        
        result_low = handler.handle_queue_overflow(current_depth=100)
        result_high = handler.handle_queue_overflow(current_depth=200)
        
        # Higher overflow should suggest longer retry
        assert result_high.retry_after >= result_low.retry_after


class TestErrorHandlerInferenceError:
    """Tests for general inference error handling."""
    
    @pytest.mark.asyncio
    async def test_memory_error_detection(self):
        """Test that memory-related errors trigger GPU recovery."""
        handler = ErrorHandler()
        
        result = await handler.handle_inference_error(
            model="llama",
            error=Exception("CUDA out of memory"),
            request_id="req-001"
        )
        
        # Should be handled as GPU memory error
        assert result.action_taken in [
            RecoveryAction.UNLOAD_MODEL,
            RecoveryAction.GRACEFUL_DEGRADATION
        ]
    
    @pytest.mark.asyncio
    async def test_load_error_detection(self):
        """Test that load-related errors trigger model load handling."""
        handler = ErrorHandler()
        
        result = await handler.handle_inference_error(
            model="llama",
            error=Exception("Failed to load model weights"),
            request_id="req-001"
        )
        
        # Should suggest retry for load errors
        assert result.action_taken in [
            RecoveryAction.RETRY,
            RecoveryAction.GRACEFUL_DEGRADATION
        ]
    
    @pytest.mark.asyncio
    async def test_generic_error_handling(self):
        """Test generic inference errors suggest retry."""
        handler = ErrorHandler()
        
        result = await handler.handle_inference_error(
            model="llama",
            error=Exception("Unknown error"),
            request_id="req-001"
        )
        
        assert result.action_taken == RecoveryAction.RETRY
        assert result.retry_after is not None


class TestErrorHandlerStats:
    """Tests for error statistics tracking."""
    
    @pytest.mark.asyncio
    async def test_error_stats_tracking(self):
        """Test that errors are tracked for statistics."""
        handler = ErrorHandler()
        
        # Generate some errors
        await handler.handle_model_load_failure("llama", Exception("Error 1"))
        await handler.handle_model_load_failure("llama", Exception("Error 2"))
        handler.handle_queue_overflow(100)
        
        stats = handler.get_error_stats()
        
        assert stats["total_errors"] == 3
        assert "model_load_failure" in stats["errors_by_type"]
        assert stats["errors_by_type"]["model_load_failure"] == 2
        assert stats["errors_by_type"]["queue_overflow"] == 1
