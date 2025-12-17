"""
Tests for the Response Standardization System.

Requirements: 7.2 - Return standard JSON responses without streaming
Requirements: 7.3 - Maintain response format consistency across different models
Requirements: 7.4 - Return appropriate HTTP status codes with error details
"""

import pytest
import json
from datetime import datetime

from hyper_swap_station.response_handler import (
    ResponseHandler,
    StandardResponse,
    InferenceResponseData,
    ErrorDetail,
    ErrorCode,
    InferenceException,
    ModelLoadException,
    GPUMemoryException,
    QueueOverflowException,
)


class TestStandardResponse:
    """Tests for StandardResponse dataclass."""
    
    def test_success_response_to_dict(self):
        """Test successful response serialization."""
        response = StandardResponse(
            success=True,
            data={"text": "Hello world", "model": "llama"},
            request_id="req-123"
        )
        result = response.to_dict()
        
        assert result["success"] is True
        assert result["data"]["text"] == "Hello world"
        assert result["request_id"] == "req-123"
        assert "timestamp" in result
    
    def test_error_response_to_dict(self):
        """Test error response serialization."""
        response = StandardResponse(
            success=False,
            error={"code": "ERROR", "message": "Something went wrong"},
            request_id="req-456"
        )
        result = response.to_dict()
        
        assert result["success"] is False
        assert result["error"]["code"] == "ERROR"
        assert "data" not in result


class TestInferenceResponseData:
    """Tests for InferenceResponseData dataclass."""
    
    def test_to_dict_contains_all_fields(self):
        """
        Test that inference response contains all required fields.
        
        Requirements: 7.2, 7.3 - Standard JSON format consistency
        """
        data = InferenceResponseData(
            text="Generated text",
            model="llama-3-8b",
            tokens_generated=50,
            processing_time=1.5,
            queue_time=0.2
        )
        result = data.to_dict()
        
        assert result["text"] == "Generated text"
        assert result["model"] == "llama-3-8b"
        assert result["tokens_generated"] == 50
        assert result["processing_time"] == 1.5
        assert result["queue_time"] == 0.2


class TestErrorDetail:
    """Tests for ErrorDetail dataclass."""
    
    def test_to_dict_basic(self):
        """Test basic error detail serialization."""
        error = ErrorDetail(
            code="VALIDATION_ERROR",
            message="Invalid input"
        )
        result = error.to_dict()
        
        assert result["code"] == "VALIDATION_ERROR"
        assert result["message"] == "Invalid input"
        assert "details" not in result
        assert "retry_after" not in result
    
    def test_to_dict_with_details_and_retry(self):
        """Test error detail with all fields."""
        error = ErrorDetail(
            code="QUEUE_OVERFLOW",
            message="Queue is full",
            details={"queue_depth": 100},
            retry_after=30
        )
        result = error.to_dict()
        
        assert result["details"]["queue_depth"] == 100
        assert result["retry_after"] == 30


class TestResponseHandler:
    """Tests for ResponseHandler static methods."""
    
    def test_success_response_format(self):
        """
        Test success response has correct format.
        
        Requirements: 7.2 - Return standard JSON responses
        """
        response = ResponseHandler.success_response(
            data={"key": "value"},
            request_id="req-789"
        )
        
        assert response.status_code == 200
        content = json.loads(response.body)
        assert content["success"] is True
        assert content["data"]["key"] == "value"
    
    def test_inference_response_format(self):
        """
        Test inference response has consistent format.
        
        Requirements: 7.3 - Maintain response format consistency
        """
        response = ResponseHandler.inference_response(
            text="Hello",
            model="llama",
            tokens_generated=10,
            processing_time=0.5,
            queue_time=0.1,
            request_id="req-001"
        )
        
        assert response.status_code == 200
        content = json.loads(response.body)
        assert content["success"] is True
        assert content["data"]["text"] == "Hello"
        assert content["data"]["model"] == "llama"
        assert content["data"]["tokens_generated"] == 10
    
    def test_authentication_error_status_code(self):
        """
        Test authentication error returns 401.
        
        Requirements: 7.4 - Return appropriate HTTP status codes
        """
        response = ResponseHandler.authentication_error()
        
        assert response.status_code == 401
        content = json.loads(response.body)
        assert content["success"] is False
        assert content["error"]["code"] == "AUTHENTICATION_FAILED"
    
    def test_model_load_error_status_code(self):
        """
        Test model load error returns 502.
        
        Requirements: 7.4 - Return appropriate HTTP status codes
        """
        response = ResponseHandler.model_load_error(
            model="llama",
            reason="File not found"
        )
        
        assert response.status_code == 502
        content = json.loads(response.body)
        assert content["error"]["code"] == "MODEL_LOAD_FAILED"
        assert "llama" in content["error"]["details"]["model"]
    
    def test_gpu_memory_error_with_retry(self):
        """
        Test GPU memory error includes retry guidance.
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        """
        response = ResponseHandler.gpu_memory_error(
            model="llama",
            retry_after=60
        )
        
        assert response.status_code == 507
        content = json.loads(response.body)
        assert content["error"]["retry_after"] == 60
        assert "Retry-After" in response.headers
    
    def test_queue_overflow_error_with_retry(self):
        """
        Test queue overflow error includes retry guidance.
        
        Requirements: 7.4, 7.5 - Error details with retry guidance
        """
        response = ResponseHandler.queue_overflow_error(
            queue_depth=100,
            max_queue_size=100,
            retry_after=30
        )
        
        assert response.status_code == 429
        content = json.loads(response.body)
        assert content["error"]["code"] == "QUEUE_OVERFLOW"
        assert content["error"]["details"]["current_queue_depth"] == 100
        assert content["error"]["retry_after"] == 30
    
    def test_service_unavailable_error(self):
        """Test service unavailable error returns 503."""
        response = ResponseHandler.service_unavailable_error(
            reason="Warmup not complete"
        )
        
        assert response.status_code == 503
        content = json.loads(response.body)
        assert content["error"]["code"] == "SERVICE_UNAVAILABLE"


class TestInferenceExceptions:
    """Tests for custom exception classes."""
    
    def test_inference_exception_to_response(self):
        """Test InferenceException converts to proper response."""
        exc = InferenceException(
            message="Test error",
            status_code=500,
            code="TEST_ERROR",
            request_id="req-test"
        )
        
        response = exc.to_response()
        assert response.status_code == 500
        content = json.loads(response.body)
        assert content["error"]["code"] == "TEST_ERROR"
    
    def test_model_load_exception(self):
        """Test ModelLoadException has correct attributes."""
        exc = ModelLoadException(
            model="llama",
            reason="File not found"
        )
        
        assert exc.model == "llama"
        assert exc.reason == "File not found"
        assert exc.status_code == 502
        
        response = exc.to_response()
        content = json.loads(response.body)
        assert content["error"]["details"]["model"] == "llama"
    
    def test_gpu_memory_exception(self):
        """Test GPUMemoryException has retry guidance."""
        exc = GPUMemoryException(
            model="llama",
            retry_after=60
        )
        
        assert exc.model == "llama"
        assert exc.retry_after == 60
        assert exc.status_code == 507
    
    def test_queue_overflow_exception(self):
        """Test QueueOverflowException has queue details."""
        exc = QueueOverflowException(
            queue_depth=100,
            max_queue_size=100,
            retry_after=30
        )
        
        assert exc.queue_depth == 100
        assert exc.max_queue_size == 100
        assert exc.status_code == 429
