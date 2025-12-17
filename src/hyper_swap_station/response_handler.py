"""
Response Standardization System for Hyper-Swap Local Inference Station

Implements consistent JSON response format across models, error handling
with appropriate HTTP status codes, and response format consistency.

Requirements: 7.2 - Return standard JSON responses without streaming
Requirements: 7.3 - Maintain response format consistency across different models
Requirements: 7.4 - Return appropriate HTTP status codes with error details
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Optional, Dict, Any, Union

from fastapi import HTTPException
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class ErrorCode(IntEnum):
    """Standard error codes for the inference system."""
    # Client errors (4xx)
    INVALID_REQUEST = 400
    AUTHENTICATION_FAILED = 401
    FORBIDDEN = 403
    MODEL_NOT_FOUND = 404
    VALIDATION_ERROR = 422
    QUEUE_OVERFLOW = 429
    
    # Server errors (5xx)
    INTERNAL_ERROR = 500
    MODEL_LOAD_FAILED = 502
    SERVICE_UNAVAILABLE = 503
    GPU_MEMORY_EXHAUSTED = 507
    INFERENCE_TIMEOUT = 504


@dataclass
class StandardResponse:
    """
    Standard response format for all API responses.
    
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    """
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None
    request_id: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            "success": self.success,
            "timestamp": self.timestamp,
        }
        if self.request_id:
            result["request_id"] = self.request_id
        if self.data is not None:
            result["data"] = self.data
        if self.error is not None:
            result["error"] = self.error
        return result


@dataclass
class InferenceResponseData:
    """
    Standardized inference response data.
    
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    """
    text: str
    model: str
    tokens_generated: int
    processing_time: float
    queue_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "model": self.model,
            "tokens_generated": self.tokens_generated,
            "processing_time": self.processing_time,
            "queue_time": self.queue_time,
        }


@dataclass
class ErrorDetail:
    """
    Standardized error detail structure.
    
    Requirements: 7.4 - Return appropriate HTTP status codes with error details
    """
    code: str
    message: str
    details: Optional[Dict[str, Any]] = None
    retry_after: Optional[int] = None  # Seconds to wait before retry
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            result["details"] = self.details
        if self.retry_after is not None:
            result["retry_after"] = self.retry_after
        return result


class ResponseHandler:
    """
    Handles response standardization and error formatting.
    
    Provides consistent JSON response format across all models and
    appropriate HTTP status codes for different error conditions.
    
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    Requirements: 7.4 - Return appropriate HTTP status codes with error details
    """
    
    @staticmethod
    def success_response(
        data: Dict[str, Any],
        request_id: Optional[str] = None,
        status_code: int = 200
    ) -> JSONResponse:
        """
        Create a successful response with standardized format.
        
        Args:
            data: Response data
            request_id: Optional request identifier
            status_code: HTTP status code (default 200)
            
        Returns:
            JSONResponse with standardized format
        """
        response = StandardResponse(
            success=True,
            data=data,
            request_id=request_id
        )
        return JSONResponse(
            status_code=status_code,
            content=response.to_dict()
        )
    
    @staticmethod
    def inference_response(
        text: str,
        model: str,
        tokens_generated: int,
        processing_time: float,
        queue_time: float = 0.0,
        request_id: Optional[str] = None
    ) -> JSONResponse:
        """
        Create a standardized inference response.
        
        Requirements: 7.2 - Return standard JSON responses without streaming
        Requirements: 7.3 - Maintain response format consistency across different models
        
        Args:
            text: Generated text output
            model: Model that generated the response
            tokens_generated: Number of tokens generated
            processing_time: Time spent processing in seconds
            queue_time: Time spent in queue in seconds
            request_id: Optional request identifier
            
        Returns:
            JSONResponse with standardized inference format
        """
        data = InferenceResponseData(
            text=text,
            model=model,
            tokens_generated=tokens_generated,
            processing_time=processing_time,
            queue_time=queue_time
        )
        return ResponseHandler.success_response(
            data=data.to_dict(),
            request_id=request_id
        )
    
    @staticmethod
    def error_response(
        status_code: int,
        code: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        retry_after: Optional[int] = None
    ) -> JSONResponse:
        """
        Create an error response with standardized format.
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        
        Args:
            status_code: HTTP status code
            code: Error code string
            message: Human-readable error message
            details: Optional additional error details
            request_id: Optional request identifier
            retry_after: Optional seconds to wait before retry
            
        Returns:
            JSONResponse with standardized error format
        """
        error_detail = ErrorDetail(
            code=code,
            message=message,
            details=details,
            retry_after=retry_after
        )
        response = StandardResponse(
            success=False,
            error=error_detail.to_dict(),
            request_id=request_id
        )
        
        headers = {}
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        
        return JSONResponse(
            status_code=status_code,
            content=response.to_dict(),
            headers=headers if headers else None
        )
    
    @staticmethod
    def authentication_error(
        message: str = "Invalid or missing API key",
        request_id: Optional[str] = None
    ) -> JSONResponse:
        """
        Create an authentication error response.
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        """
        return ResponseHandler.error_response(
            status_code=ErrorCode.AUTHENTICATION_FAILED,
            code="AUTHENTICATION_FAILED",
            message=message,
            request_id=request_id
        )
    
    @staticmethod
    def model_not_found_error(
        model: str,
        request_id: Optional[str] = None
    ) -> JSONResponse:
        """Create a model not found error response."""
        return ResponseHandler.error_response(
            status_code=ErrorCode.MODEL_NOT_FOUND,
            code="MODEL_NOT_FOUND",
            message=f"Model '{model}' not found or not available",
            details={"model": model},
            request_id=request_id
        )
    
    @staticmethod
    def model_load_error(
        model: str,
        reason: str,
        request_id: Optional[str] = None
    ) -> JSONResponse:
        """
        Create a model loading error response.
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        """
        return ResponseHandler.error_response(
            status_code=ErrorCode.MODEL_LOAD_FAILED,
            code="MODEL_LOAD_FAILED",
            message=f"Failed to load model '{model}'",
            details={"model": model, "reason": reason},
            request_id=request_id
        )
    
    @staticmethod
    def gpu_memory_error(
        model: str,
        request_id: Optional[str] = None,
        retry_after: int = 60
    ) -> JSONResponse:
        """
        Create a GPU memory exhaustion error response.
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        """
        return ResponseHandler.error_response(
            status_code=ErrorCode.GPU_MEMORY_EXHAUSTED,
            code="GPU_MEMORY_EXHAUSTED",
            message="GPU memory exhausted. The system will attempt recovery.",
            details={"model": model, "action": "automatic_recovery"},
            request_id=request_id,
            retry_after=retry_after
        )
    
    @staticmethod
    def queue_overflow_error(
        queue_depth: int,
        max_queue_size: int,
        request_id: Optional[str] = None,
        retry_after: int = 30
    ) -> JSONResponse:
        """
        Create a queue overflow error response with retry guidance.
        
        Requirements: 7.4 - Return appropriate HTTP status codes with error details
        Requirements: 7.5 - Provide reasonable response times (via retry guidance)
        """
        return ResponseHandler.error_response(
            status_code=ErrorCode.QUEUE_OVERFLOW,
            code="QUEUE_OVERFLOW",
            message="Request queue is full. Please retry later.",
            details={
                "current_queue_depth": queue_depth,
                "max_queue_size": max_queue_size,
                "suggestion": "Reduce request rate or wait for queue to drain"
            },
            request_id=request_id,
            retry_after=retry_after
        )
    
    @staticmethod
    def service_unavailable_error(
        reason: str,
        request_id: Optional[str] = None,
        retry_after: int = 10
    ) -> JSONResponse:
        """Create a service unavailable error response."""
        return ResponseHandler.error_response(
            status_code=ErrorCode.SERVICE_UNAVAILABLE,
            code="SERVICE_UNAVAILABLE",
            message="Service temporarily unavailable",
            details={"reason": reason},
            request_id=request_id,
            retry_after=retry_after
        )
    
    @staticmethod
    def inference_error(
        model: str,
        reason: str,
        request_id: Optional[str] = None
    ) -> JSONResponse:
        """Create an inference error response."""
        return ResponseHandler.error_response(
            status_code=ErrorCode.INTERNAL_ERROR,
            code="INFERENCE_ERROR",
            message=f"Inference failed for model '{model}'",
            details={"model": model, "reason": reason},
            request_id=request_id
        )
    
    @staticmethod
    def validation_error(
        message: str,
        field_errors: Optional[Dict[str, str]] = None,
        request_id: Optional[str] = None
    ) -> JSONResponse:
        """Create a validation error response."""
        return ResponseHandler.error_response(
            status_code=ErrorCode.VALIDATION_ERROR,
            code="VALIDATION_ERROR",
            message=message,
            details={"field_errors": field_errors} if field_errors else None,
            request_id=request_id
        )
    
    @staticmethod
    def internal_error(
        message: str = "An internal error occurred",
        request_id: Optional[str] = None
    ) -> JSONResponse:
        """Create an internal server error response."""
        return ResponseHandler.error_response(
            status_code=ErrorCode.INTERNAL_ERROR,
            code="INTERNAL_ERROR",
            message=message,
            request_id=request_id
        )


class InferenceException(Exception):
    """
    Base exception for inference-related errors.
    
    Can be caught by exception handlers to produce standardized responses.
    """
    
    def __init__(
        self,
        message: str,
        status_code: int = 500,
        code: str = "INFERENCE_ERROR",
        details: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        retry_after: Optional[int] = None
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details
        self.request_id = request_id
        self.retry_after = retry_after
    
    def to_response(self) -> JSONResponse:
        """Convert exception to standardized JSON response."""
        return ResponseHandler.error_response(
            status_code=self.status_code,
            code=self.code,
            message=self.message,
            details=self.details,
            request_id=self.request_id,
            retry_after=self.retry_after
        )


class ModelLoadException(InferenceException):
    """Exception raised when model loading fails."""
    
    def __init__(
        self,
        model: str,
        reason: str,
        request_id: Optional[str] = None
    ):
        super().__init__(
            message=f"Failed to load model '{model}': {reason}",
            status_code=ErrorCode.MODEL_LOAD_FAILED,
            code="MODEL_LOAD_FAILED",
            details={"model": model, "reason": reason},
            request_id=request_id
        )
        self.model = model
        self.reason = reason


class GPUMemoryException(InferenceException):
    """Exception raised when GPU memory is exhausted."""
    
    def __init__(
        self,
        model: str,
        request_id: Optional[str] = None,
        retry_after: int = 60
    ):
        super().__init__(
            message="GPU memory exhausted",
            status_code=ErrorCode.GPU_MEMORY_EXHAUSTED,
            code="GPU_MEMORY_EXHAUSTED",
            details={"model": model, "action": "automatic_recovery"},
            request_id=request_id,
            retry_after=retry_after
        )
        self.model = model


class QueueOverflowException(InferenceException):
    """Exception raised when the request queue is full."""
    
    def __init__(
        self,
        queue_depth: int,
        max_queue_size: int,
        request_id: Optional[str] = None,
        retry_after: int = 30
    ):
        super().__init__(
            message="Request queue is full",
            status_code=ErrorCode.QUEUE_OVERFLOW,
            code="QUEUE_OVERFLOW",
            details={
                "current_queue_depth": queue_depth,
                "max_queue_size": max_queue_size,
                "suggestion": "Reduce request rate or wait for queue to drain"
            },
            request_id=request_id,
            retry_after=retry_after
        )
        self.queue_depth = queue_depth
        self.max_queue_size = max_queue_size


# Global response handler instance
response_handler = ResponseHandler()
