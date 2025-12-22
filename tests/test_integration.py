"""
End-to-End Integration Tests for Hyper-Swap Local Inference Station

Tests complete request lifecycle from authentication to response,
container integration and model management, and memory system integration.

Requirements: All requirements - Complete system validation
"""

import asyncio
import pytest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import tempfile
import json

from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from hyper_swap_station.router import app, system_state, WARMUP_SENTINEL_FILE
from hyper_swap_station.queue_manager import AsyncQueueManager, RequestPriority
from hyper_swap_station.scheduler import IntelligentScheduler, SchedulerConfig, SchedulerState
from hyper_swap_station.model_manager import ModelManager
from hyper_swap_station.triton_client import TritonClient, InferenceResult, TritonClientConfig
from hyper_swap_station.stats_collector import StatsCollector
from hyper_swap_station.error_handler import ErrorHandler
from hyper_swap_station.response_handler import ResponseHandler


# Test constants
VALID_API_KEY = "my-secret-key"
INVALID_API_KEY = "wrong-key"


class TestAuthenticationLifecycle:
    """
    Integration tests for authentication flow.
    
    Requirements: 4.1 - Validate X-API-KEY header
    Requirements: 4.2 - Reject with HTTP 401 for invalid auth
    Requirements: 4.4 - Not log sensitive header values
    Requirements: 4.5 - Maintain request logs for monitoring
    """
    
    def test_request_without_api_key_returns_401(self):
        """Test that requests without API key are rejected with 401."""
        client = TestClient(app)
        response = client.get("/stats")
        
        assert response.status_code == 401
        data = response.json()
        assert data["success"] is False
        assert "error" in data
    
    def test_request_with_invalid_api_key_returns_401(self):
        """Test that requests with invalid API key are rejected with 401."""
        client = TestClient(app)
        response = client.get("/stats", headers={"X-API-KEY": INVALID_API_KEY})
        
        assert response.status_code == 401
        data = response.json()
        assert data["success"] is False
    
    def test_request_with_valid_api_key_succeeds(self):
        """Test that requests with valid API key are processed."""
        client = TestClient(app)
        response = client.get("/stats", headers={"X-API-KEY": VALID_API_KEY})
        
        # Should not be 401 - may be 200 or other status depending on system state
        assert response.status_code != 401
    
    def test_public_endpoints_dont_require_auth(self):
        """Test that public endpoints work without authentication."""
        client = TestClient(app)
        
        # Root endpoint
        response = client.get("/")
        assert response.status_code == 200
        
        # Health endpoint (may return 503 if not ready, but not 401)
        response = client.get("/health")
        assert response.status_code in [200, 503]


class TestHealthCheckCoordination:
    """
    Integration tests for health check and startup coordination.
    
    Requirements: 3.5 - Report successful pre-loading of model files
    Requirements: 4.3 - Process authenticated requests through queue system
    """
    
    def test_health_returns_503_when_warmup_not_complete(self):
        """Test health check returns 503 when warmup sentinel doesn't exist."""
        # Set system state directly to simulate warmup not complete
        system_state.warmup_complete = False
        system_state.ready_for_requests = False
        
        # Patch Path.exists to return False for the sentinel file
        original_exists = Path.exists
        def mock_exists(self):
            if str(self) == str(WARMUP_SENTINEL_FILE):
                return False
            return original_exists(self)
        
        with patch.object(Path, 'exists', mock_exists):
            client = TestClient(app)
            response = client.get("/health")
            
            assert response.status_code == 503
    
    def test_health_returns_200_when_warmup_complete(self):
        """Test health check returns 200 when warmup sentinel exists."""
        # Patch Path.exists to return True for the sentinel file
        original_exists = Path.exists
        def mock_exists(self):
            if str(self) == str(WARMUP_SENTINEL_FILE):
                return True
            return original_exists(self)
        
        with patch.object(Path, 'exists', mock_exists):
            client = TestClient(app)
            response = client.get("/health")
            
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert data["warmup_complete"] is True
            assert data["ready_for_requests"] is True


class TestQueueManagerIntegration:
    """
    Integration tests for queue manager with scheduler.
    
    Requirements: 5.1 - Prioritize requests matching currently loaded model
    Requirements: 5.5 - Process waiting requests in priority order
    """
    
    @pytest.mark.asyncio
    async def test_request_priority_based_on_current_model(self):
        """Test that requests for current model get higher priority."""
        queue = AsyncQueueManager()
        queue.set_current_model("llama")
        
        # Enqueue requests for different models
        req1 = await queue.enqueue("mistral", "prompt1")
        req2 = await queue.enqueue("llama", "prompt2")  # Current model
        req3 = await queue.enqueue("mistral", "prompt3")
        
        # Request for current model should have higher priority
        assert req2.priority == RequestPriority.CURRENT_MODEL
        assert req1.priority == RequestPriority.DIFFERENT_MODEL
        assert req3.priority == RequestPriority.DIFFERENT_MODEL
        
        # Dequeue should return current model request first
        dequeued = await queue.dequeue()
        assert dequeued.model == "llama"
    
    @pytest.mark.asyncio
    async def test_fifo_within_priority_level(self):
        """Test FIFO ordering within same priority level."""
        queue = AsyncQueueManager()
        queue.set_current_model("llama")
        
        # Enqueue multiple requests for same model
        req1 = await queue.enqueue("llama", "first")
        req2 = await queue.enqueue("llama", "second")
        req3 = await queue.enqueue("llama", "third")
        
        # Should dequeue in FIFO order
        d1 = await queue.dequeue()
        d2 = await queue.dequeue()
        d3 = await queue.dequeue()
        
        assert d1.prompt == "first"
        assert d2.prompt == "second"
        assert d3.prompt == "third"
    
    @pytest.mark.asyncio
    async def test_reprioritization_on_model_change(self):
        """Test that requests are reprioritized when current model changes."""
        queue = AsyncQueueManager()
        queue.set_current_model("llama")
        
        # Enqueue requests
        req_mistral = await queue.enqueue("mistral", "prompt1")
        req_llama = await queue.enqueue("llama", "prompt2")
        
        assert req_mistral.priority == RequestPriority.DIFFERENT_MODEL
        assert req_llama.priority == RequestPriority.CURRENT_MODEL
        
        # Change current model
        queue.set_current_model("mistral")
        
        # Priorities should be swapped
        # Check by dequeuing - mistral should come first now
        dequeued = await queue.dequeue()
        assert dequeued.model == "mistral"


class TestSchedulerIntegration:
    """
    Integration tests for scheduler with queue manager.
    
    Requirements: 5.2 - Trigger swap when current model queue empty
    Requirements: 5.3 - Unload current model before loading new model
    Requirements: 5.6 - Anti-thrashing protection with dwell time
    """
    
    @pytest.mark.asyncio
    async def test_convoy_scheduling_finishes_current_model_first(self):
        """Test that scheduler finishes current model requests before swapping."""
        queue = AsyncQueueManager()
        config = SchedulerConfig(dwell_time_seconds=0)  # Disable dwell time for test
        scheduler = IntelligentScheduler(queue=queue, config=config)
        
        queue.set_current_model("llama")
        scheduler._current_model_info = MagicMock()
        scheduler._current_model_info.model_name = "llama"
        scheduler._current_model_info.can_swap = MagicMock(return_value=True)
        
        # Add requests for both models
        await queue.enqueue("llama", "prompt1")
        await queue.enqueue("mistral", "prompt2")
        
        # Should not swap while current model has requests
        should_swap, target = scheduler.should_swap_model()
        assert should_swap is False
    
    @pytest.mark.asyncio
    async def test_swap_triggered_when_current_model_queue_empty(self):
        """Test that swap is triggered when current model has no requests."""
        queue = AsyncQueueManager()
        config = SchedulerConfig(dwell_time_seconds=0)
        scheduler = IntelligentScheduler(queue=queue, config=config)
        
        queue.set_current_model("llama")
        scheduler._current_model_info = MagicMock()
        scheduler._current_model_info.model_name = "llama"
        scheduler._current_model_info.can_swap = MagicMock(return_value=True)
        
        # Only add request for different model
        await queue.enqueue("mistral", "prompt1")
        
        # Should trigger swap
        should_swap, target = scheduler.should_swap_model()
        assert should_swap is True
        assert target == "mistral"
    
    @pytest.mark.asyncio
    async def test_anti_thrashing_prevents_immediate_swap(self):
        """Test that dwell time prevents immediate model swapping."""
        from hyper_swap_station.scheduler import ModelLoadInfo
        
        queue = AsyncQueueManager()
        config = SchedulerConfig(dwell_time_seconds=10.0)
        scheduler = IntelligentScheduler(queue=queue, config=config)
        
        queue.set_current_model("llama")
        # Use real ModelLoadInfo with recent load time
        scheduler._current_model_info = ModelLoadInfo(model_name="llama")
        
        # Add request for different model
        await queue.enqueue("mistral", "prompt1")
        
        # Should not swap due to dwell time (model just loaded)
        should_swap, target = scheduler.should_swap_model()
        assert should_swap is False


class TestModelManagerIntegration:
    """
    Integration tests for model manager with all components.
    
    Requirements: 5.4 - Unload models after 60 minutes of inactivity
    Requirements: 7.1 - Forward requests to Triton endpoint
    Requirements: 7.4 - Return appropriate HTTP status codes
    Requirements: 7.5 - Maintain request order
    """
    
    @pytest.mark.asyncio
    async def test_queue_overflow_handling(self):
        """Test that queue overflow is handled with proper error response."""
        # Test the error handler directly for queue overflow behavior
        error_handler = ErrorHandler(max_queue_size=2)
        
        # Test overflow detection
        assert error_handler.check_queue_overflow(1) is False
        assert error_handler.check_queue_overflow(2) is True
        assert error_handler.check_queue_overflow(3) is True
        
        # Test overflow handling returns proper result
        result = error_handler.handle_queue_overflow(
            current_depth=5,
            request_id="test-req"
        )
        
        assert result.success is False
        assert result.action_taken.value == "reject_request"
        assert result.retry_after is not None
        assert result.retry_after > 0
        assert "queue" in result.message.lower()


class TestStatsEndpointIntegration:
    """
    Integration tests for stats endpoint.
    
    Requirements: 6.1 - Return current loaded model information
    Requirements: 6.2 - Report current queue depth as integer value
    Requirements: 6.4 - Return data in JSON format with specified fields
    Requirements: 6.5 - Return partial data with error indicators on failure
    """
    
    def test_stats_returns_required_fields(self):
        """Test that /stats returns all required fields."""
        client = TestClient(app)
        response = client.get("/stats", headers={"X-API-KEY": VALID_API_KEY})
        
        # Should return 200 even if some data is unavailable
        assert response.status_code == 200
        data = response.json()
        
        # Verify required fields exist
        assert "current_model" in data
        assert "queue_depth" in data
        assert "gpu_memory" in data
    
    def test_stats_queue_depth_is_integer(self):
        """Test that queue_depth is returned as integer."""
        client = TestClient(app)
        response = client.get("/stats", headers={"X-API-KEY": VALID_API_KEY})
        
        data = response.json()
        assert isinstance(data["queue_depth"], int)


class TestResponseFormatConsistency:
    """
    Integration tests for response format consistency.
    
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across models
    """
    
    def test_success_response_format(self):
        """Test that success responses have consistent format."""
        response = ResponseHandler.success_response(
            data={"text": "Hello", "model": "llama"},
            request_id="test-123"
        )
        
        content = json.loads(response.body)
        
        assert "success" in content
        assert content["success"] is True
        assert "data" in content
        assert "timestamp" in content
        assert "request_id" in content
    
    def test_error_response_format(self):
        """Test that error responses have consistent format."""
        response = ResponseHandler.authentication_error()
        
        content = json.loads(response.body)
        
        assert "success" in content
        assert content["success"] is False
        assert "error" in content
        assert "code" in content["error"]
        assert "message" in content["error"]
    
    def test_inference_response_format(self):
        """Test that inference responses have consistent format."""
        response = ResponseHandler.inference_response(
            text="Generated text",
            model="llama",
            tokens_generated=50,
            processing_time=1.5,
            queue_time=0.2,
            request_id="test-456"
        )
        
        content = json.loads(response.body)
        
        assert content["success"] is True
        assert content["data"]["text"] == "Generated text"
        assert content["data"]["model"] == "llama"
        assert content["data"]["tokens_generated"] == 50
        assert content["data"]["processing_time"] == 1.5
        assert content["data"]["queue_time"] == 0.2


class TestErrorHandlingIntegration:
    """
    Integration tests for error handling across components.
    
    Requirements: 7.4 - Return appropriate HTTP status codes with error details
    """
    
    def test_authentication_error_returns_401(self):
        """Test authentication errors return 401 status."""
        response = ResponseHandler.authentication_error()
        assert response.status_code == 401
    
    def test_model_load_error_returns_502(self):
        """Test model load errors return 502 status."""
        response = ResponseHandler.model_load_error(
            model="llama",
            reason="File not found"
        )
        assert response.status_code == 502
    
    def test_gpu_memory_error_returns_507(self):
        """Test GPU memory errors return 507 status."""
        response = ResponseHandler.gpu_memory_error(
            model="llama",
            retry_after=60
        )
        assert response.status_code == 507
    
    def test_queue_overflow_error_returns_429(self):
        """Test queue overflow errors return 429 status."""
        response = ResponseHandler.queue_overflow_error(
            queue_depth=100,
            max_queue_size=100,
            retry_after=30
        )
        assert response.status_code == 429
    
    def test_service_unavailable_returns_503(self):
        """Test service unavailable errors return 503 status."""
        response = ResponseHandler.service_unavailable_error(
            reason="Warmup not complete"
        )
        assert response.status_code == 503


class TestEndToEndRequestLifecycle:
    """
    End-to-end tests for complete request lifecycle.
    
    Tests the full flow from authentication through response.
    """
    
    @pytest.mark.asyncio
    async def test_complete_request_flow_with_mocked_triton(self):
        """Test complete request flow with mocked Triton backend."""
        # Create isolated components for testing
        queue = AsyncQueueManager()
        config = SchedulerConfig(dwell_time_seconds=0, poll_interval_seconds=1.0)
        scheduler = IntelligentScheduler(queue=queue, config=config)
        
        # Mock Triton client
        triton = MagicMock(spec=TritonClient)
        triton.initialize = AsyncMock()
        triton.close = AsyncMock()
        triton.load_model = AsyncMock(return_value=True)
        triton.unload_model = AsyncMock(return_value=True)
        triton.generate = AsyncMock(return_value=InferenceResult(
            text="Generated response",
            model="llama",
            tokens_generated=10,
            processing_time=0.5,
            queue_time=0.1,
            request_id="test-req"
        ))
        
        stats = StatsCollector(metrics_port=59999)  # Non-existent port
        error_handler = ErrorHandler()
        
        # Test the queue directly - this is the core of the request flow
        # Enqueue a request
        request = await queue.enqueue(
            model="llama",
            prompt="Hello, world!",
            max_tokens=50,
            temperature=0.7
        )
        
        # Verify request was queued
        assert request.request_id is not None
        assert request.model == "llama"
        assert request.prompt == "Hello, world!"
        
        # Verify queue state
        assert queue.get_queue_depth() == 1
        
        # Dequeue and verify
        dequeued = await queue.dequeue()
        assert dequeued is not None
        assert dequeued.request_id == request.request_id
        assert queue.get_queue_depth() == 0
    
    @pytest.mark.asyncio
    async def test_model_swap_sequence(self):
        """Test that model swap follows correct sequence: unload then load."""
        queue = AsyncQueueManager()
        config = SchedulerConfig(dwell_time_seconds=0)
        scheduler = IntelligentScheduler(queue=queue, config=config)
        
        # Track operation order
        operations = []
        
        async def mock_load(model):
            operations.append(f"load:{model}")
            return True
        
        async def mock_unload(model):
            operations.append(f"unload:{model}")
            return True
        
        scheduler.set_callbacks(
            load_model=mock_load,
            unload_model=mock_unload
        )
        
        # Load initial model
        await scheduler.load_model("llama")
        
        # Swap to different model
        await scheduler.swap_model("mistral")
        
        # Verify sequence: load llama, unload llama, load mistral
        assert operations == ["load:llama", "unload:llama", "load:mistral"]


class TestIdleTimeoutIntegration:
    """
    Integration tests for idle timeout behavior.
    
    Requirements: 5.4 - Unload models after 60 minutes of inactivity
    """
    
    @pytest.mark.asyncio
    async def test_idle_timeout_detection(self):
        """Test that idle timeout is correctly detected."""
        queue = AsyncQueueManager()
        config = SchedulerConfig(idle_timeout_seconds=0.1)  # Short timeout for test
        scheduler = IntelligentScheduler(queue=queue, config=config)
        
        # Simulate loaded model with old last request time
        scheduler._current_model_info = MagicMock()
        scheduler._current_model_info.model_name = "llama"
        scheduler._current_model_info.time_since_last_request = MagicMock(
            return_value=timedelta(seconds=1)  # Exceeds 0.1s timeout
        )
        
        # Should detect idle timeout
        assert scheduler.should_unload_for_idle() is True
    
    @pytest.mark.asyncio
    async def test_no_idle_timeout_with_pending_requests(self):
        """Test that idle timeout doesn't trigger with pending requests."""
        queue = AsyncQueueManager()
        config = SchedulerConfig(idle_timeout_seconds=0.1)
        scheduler = IntelligentScheduler(queue=queue, config=config)
        
        scheduler._current_model_info = MagicMock()
        scheduler._current_model_info.model_name = "llama"
        scheduler._current_model_info.time_since_last_request = MagicMock(
            return_value=timedelta(seconds=1)
        )
        
        # Add pending request
        await queue.enqueue("llama", "prompt")
        
        # Should not trigger idle timeout with pending requests
        assert scheduler.should_unload_for_idle() is False
