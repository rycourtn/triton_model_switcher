"""
FastAPI Router for Hyper-Swap Local Inference Station

Provides intelligent request routing, health check coordination,
and system orchestration for the inference system.

Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
Requirements: 7.2 - Return standard JSON responses without streaming
Requirements: 7.3 - Maintain response format consistency across different models
Requirements: 7.4 - Return appropriate HTTP status codes with error details
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Any, Dict

from fastapi import FastAPI, Request, HTTPException, Depends, Header
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, Field

from .model_manager import model_manager
from .triton_client import InferenceError, ModelLoadError, ModelUnloadError
from .response_handler import (
    ResponseHandler,
    InferenceException,
    ModelLoadException,
    GPUMemoryException,
    QueueOverflowException,
    ErrorCode,
)

# Configure logging without exposing sensitive information
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Constants
WARMUP_SENTINEL_FILE = Path("/tmp/warmup_complete")
API_KEY_HEADER = "X-API-KEY"
EXPECTED_API_KEY = "my-secret-key"


class SystemState:
    """Tracks the current state of the inference system."""
    
    def __init__(self):
        self.warmup_complete: bool = False
        self.ready_for_requests: bool = False
        self.current_model: Optional[str] = None
    
    def check_warmup_status(self) -> bool:
        """Check if warmup has completed by verifying sentinel file exists."""
        self.warmup_complete = WARMUP_SENTINEL_FILE.exists()
        return self.warmup_complete
    
    def update_ready_state(self) -> bool:
        """Update and return the ready state based on warmup completion."""
        self.check_warmup_status()
        self.ready_for_requests = self.warmup_complete
        return self.ready_for_requests


# Global system state instance
system_state = SystemState()

# Paths that don't require authentication
PUBLIC_PATHS = {"/", "/health", "/docs", "/openapi.json", "/redoc"}


def log_auth_attempt(request: Request, success: bool) -> None:
    """
    Log authentication attempts without exposing sensitive header values.
    
    Requirements: 4.4 - WHEN security validation occurs, THE Authentication_System 
    SHALL not log sensitive header values
    Requirements: 4.5 - WHEN invalid authentication attempts occur, THE Security_System 
    SHALL maintain request logs for monitoring
    """
    client_host = request.client.host if request.client else "unknown"
    method = request.method
    path = request.url.path
    
    # Log without exposing the actual API key value
    has_api_key = API_KEY_HEADER in request.headers
    
    if success:
        logger.info(
            f"Authentication successful - client={client_host} method={method} path={path}"
        )
    else:
        # Log failed attempt with details for monitoring, but never the key value
        logger.warning(
            f"Authentication failed - client={client_host} method={method} path={path} "
            f"api_key_present={has_api_key}"
        )


def validate_api_key(api_key: Optional[str]) -> bool:
    """
    Validate the provided API key against the expected value.
    
    Requirements: 4.1 - WHEN any request is received, THE Model_Router SHALL validate 
    presence of X-API-KEY header with value "my-secret-key"
    """
    if api_key is None:
        return False
    return api_key == EXPECTED_API_KEY


class AuthenticationMiddleware(BaseHTTPMiddleware):
    """
    Middleware for API key authentication.
    
    Validates X-API-KEY header on all requests except public paths.
    
    Requirements: 4.1 - WHEN any request is received, THE Model_Router SHALL validate 
    presence of X-API-KEY header with value "my-secret-key"
    Requirements: 4.2 - WHEN requests lack valid authentication, THE Security_System 
    SHALL reject with HTTP 401 status
    Requirements: 7.4 - Return appropriate HTTP status codes with error details
    """
    
    async def dispatch(self, request: Request, call_next):
        # Allow public paths without authentication
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)
        
        # Get API key from header
        api_key = request.headers.get(API_KEY_HEADER)
        
        # Validate API key
        if not validate_api_key(api_key):
            log_auth_attempt(request, success=False)
            # Use standardized response format
            return ResponseHandler.authentication_error(
                message="Invalid or missing API key"
            )
        
        # Log successful authentication
        log_auth_attempt(request, success=True)
        
        # Process the request
        return await call_next(request)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle with startup coordination.
    
    Checks warmup completion status on startup and logs system state.
    Initializes the model manager and starts the scheduler.
    """
    logger.info("Starting Hyper-Swap Inference Station router...")
    
    # Check initial warmup status
    if system_state.check_warmup_status():
        logger.info("Warmup sentinel file found - system ready for requests")
        system_state.ready_for_requests = True
    else:
        logger.warning(
            f"Warmup sentinel file not found at {WARMUP_SENTINEL_FILE}. "
            "Health check will return unhealthy until warmup completes."
        )
    
    # Initialize model manager and start scheduler
    try:
        await model_manager.initialize()
        model_manager.start_scheduler()
        logger.info("Model manager initialized and scheduler started")
    except Exception as e:
        logger.error(f"Failed to initialize model manager: {e}")
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down Hyper-Swap Inference Station router...")
    try:
        await model_manager.close()
        logger.info("Model manager closed")
    except Exception as e:
        logger.error(f"Error closing model manager: {e}")


# Create FastAPI application
app = FastAPI(
    title="Hyper-Swap Local Inference Station",
    description="High-performance AI inference system with rapid model swapping",
    version="0.1.0",
    lifespan=lifespan
)

# Add authentication middleware
app.add_middleware(AuthenticationMiddleware)


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str
    warmup_complete: bool
    ready_for_requests: bool
    message: str


class InferenceRequestModel(BaseModel):
    """
    Request model for inference endpoint.
    
    Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
    """
    model: str = Field(..., description="Target model name for inference")
    prompt: str = Field(..., description="Input prompt for generation")
    max_tokens: int = Field(default=100, ge=1, le=4096, description="Maximum tokens to generate")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")


class InferenceResponseModel(BaseModel):
    """
    Response model for inference endpoint.
    
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    """
    text: str = Field(..., description="Generated text output")
    model: str = Field(..., description="Model that generated the response")
    tokens_generated: int = Field(..., description="Number of tokens generated")
    processing_time: float = Field(..., description="Time spent processing in seconds")
    queue_time: float = Field(default=0.0, description="Time spent in queue in seconds")
    request_id: Optional[str] = Field(default=None, description="Request identifier")


class StatsResponse(BaseModel):
    """
    Response model for stats endpoint.
    
    Requirements: 6.1 - Return current loaded model information
    Requirements: 6.2 - Report current queue depth as integer value
    Requirements: 6.3 - Parse Triton metrics from port 8002
    Requirements: 6.4 - Return data in JSON format with specified fields
    Requirements: 6.5 - Return partial data with error indicators on failure
    """
    current_model: Optional[str] = Field(default=None, description="Currently loaded model name")
    queue_depth: int = Field(default=0, description="Total number of queued requests")
    gpu_memory: str = Field(default="unknown", description="GPU memory usage from Triton metrics (port 8002)")
    scheduler_state: str = Field(default="unknown", description="Current scheduler state")
    queue_by_model: Dict[str, int] = Field(default_factory=dict, description="Queue depth by model")
    model_loaded_at: Optional[str] = Field(default=None, description="When current model was loaded")
    time_since_last_request: Optional[float] = Field(default=None, description="Seconds since last request")
    inference_count: int = Field(default=0, description="Total inference count from Triton metrics")
    error: Optional[str] = Field(default=None, description="Error message if metrics collection failed (partial data indicator)")


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint with startup coordination.
    
    Returns 200 OK only after the warmup completion sentinel file exists.
    This ensures the system is fully initialized before accepting inference requests.
    
    Requirements: 3.5 - WHEN warmup completes, THE RAM_Cache SHALL report successful 
    pre-loading of all target model files
    Requirements: 4.3 - WHEN authenticated requests are received, THE Model_Router 
    SHALL process them through the queue system
    """
    # Update system state by checking sentinel file
    is_ready = system_state.update_ready_state()
    
    if is_ready:
        return HealthResponse(
            status="healthy",
            warmup_complete=True,
            ready_for_requests=True,
            message="System is ready to accept inference requests"
        )
    else:
        # Return 503 Service Unavailable when not ready
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "warmup_complete": False,
                "ready_for_requests": False,
                "message": f"Waiting for warmup completion. Sentinel file not found: {WARMUP_SENTINEL_FILE}"
            }
        )


@app.get("/")
async def root():
    """Root endpoint providing basic API information."""
    return {
        "name": "Hyper-Swap Local Inference Station",
        "version": "0.1.0",
        "health_endpoint": "/health",
        "stats_endpoint": "/stats"
    }


def get_system_state() -> SystemState:
    """Dependency injection for system state."""
    return system_state


async def verify_api_key(x_api_key: Optional[str] = Header(None, alias=API_KEY_HEADER)) -> str:
    """
    Dependency for verifying API key on specific endpoints.
    
    Can be used as an alternative to middleware for fine-grained control.
    
    Requirements: 4.1 - WHEN any request is received, THE Model_Router SHALL validate 
    presence of X-API-KEY header with value "my-secret-key"
    Requirements: 4.2 - WHEN requests lack valid authentication, THE Security_System 
    SHALL reject with HTTP 401 status
    """
    if not validate_api_key(x_api_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )
    return x_api_key


@app.post("/v2/models/{model}/generate")
async def generate(
    model: str,
    request: InferenceRequestModel,
    api_key: str = Depends(verify_api_key)
) -> JSONResponse:
    """
    Generate text using the specified model.
    
    This endpoint forwards requests to Triton's generate endpoint and returns
    standardized JSON responses.
    
    Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    Requirements: 7.4 - Return appropriate HTTP status codes with error details
    
    Args:
        model: Target model name (from URL path)
        request: Inference request parameters
        api_key: Validated API key from header
        
    Returns:
        Standardized inference response
    """
    request_id = None
    
    # Check if system is ready
    if not system_state.update_ready_state():
        return ResponseHandler.service_unavailable_error(
            reason="System not ready - warmup not complete",
            retry_after=10
        )
    
    try:
        result = await model_manager.submit_request(
            model=model,
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            wait_for_result=True
        )
        
        request_id = result.get("request_id")
        
        # Check for error in result
        if "error" in result:
            error_msg = result["error"]
            error_code = result.get("error_code", "")
            retry_after = result.get("retry_after")
            
            # Handle specific error codes from model manager
            if error_code == "QUEUE_OVERFLOW":
                return ResponseHandler.queue_overflow_error(
                    queue_depth=result.get("queue_depth", 0),
                    max_queue_size=result.get("max_queue_size", 100),
                    request_id=request_id,
                    retry_after=retry_after or 30
                )
            elif error_code == "GPU_MEMORY_EXHAUSTED":
                return ResponseHandler.gpu_memory_error(
                    model=model,
                    request_id=request_id,
                    retry_after=retry_after or 60
                )
            elif error_code == "MODEL_LOAD_FAILED":
                return ResponseHandler.model_load_error(
                    model=model,
                    reason=error_msg,
                    request_id=request_id
                )
            # Fallback to detecting error types from message
            elif "memory" in error_msg.lower() or "oom" in error_msg.lower():
                return ResponseHandler.gpu_memory_error(
                    model=model,
                    request_id=request_id
                )
            elif "load" in error_msg.lower():
                return ResponseHandler.model_load_error(
                    model=model,
                    reason=error_msg,
                    request_id=request_id
                )
            else:
                return ResponseHandler.inference_error(
                    model=model,
                    reason=error_msg,
                    request_id=request_id
                )
        
        # Return standardized success response
        return ResponseHandler.inference_response(
            text=result.get("text", ""),
            model=result.get("model", model),
            tokens_generated=result.get("tokens_generated", 0),
            processing_time=result.get("processing_time", 0.0),
            queue_time=result.get("queue_time", 0.0),
            request_id=request_id
        )
        
    except ModelLoadError as e:
        logger.error(f"Model load error for '{model}': {e}")
        return ResponseHandler.model_load_error(
            model=model,
            reason=str(e),
            request_id=request_id
        )
    except InferenceError as e:
        logger.error(f"Inference error for model '{model}': {e}")
        error_msg = str(e).lower()
        # Check for GPU memory errors
        if "memory" in error_msg or "oom" in error_msg or "cuda" in error_msg:
            return ResponseHandler.gpu_memory_error(
                model=model,
                request_id=request_id
            )
        return ResponseHandler.inference_error(
            model=model,
            reason=str(e),
            request_id=request_id
        )
    except InferenceException as e:
        # Handle custom inference exceptions
        logger.error(f"Inference exception for model '{model}': {e}")
        return e.to_response()
    except Exception as e:
        logger.error(f"Unexpected error during inference: {e}")
        return ResponseHandler.internal_error(
            message=f"Internal server error: {str(e)}",
            request_id=request_id
        )


@app.post("/v1/inference")
async def inference(
    request: InferenceRequestModel,
    api_key: str = Depends(verify_api_key)
) -> JSONResponse:
    """
    Inference endpoint that accepts model in request body.
    
    This is an alternative to /v2/models/{model}/generate that takes
    the model name from the request body instead of the URL path.
    
    Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    """
    request_id = None
    model = request.model
    
    # Check if system is ready
    if not system_state.update_ready_state():
        return ResponseHandler.service_unavailable_error(
            reason="System not ready - warmup not complete",
            retry_after=10
        )
    
    try:
        result = await model_manager.submit_request(
            model=model,
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            wait_for_result=True
        )
        
        request_id = result.get("request_id")
        
        # Check for error in result
        if "error" in result:
            error_msg = result["error"]
            error_code = result.get("error_code", "")
            retry_after = result.get("retry_after")
            
            if error_code == "QUEUE_OVERFLOW":
                return ResponseHandler.queue_overflow_error(
                    queue_depth=result.get("queue_depth", 0),
                    max_queue_size=result.get("max_queue_size", 100),
                    request_id=request_id,
                    retry_after=retry_after or 30
                )
            elif error_code == "GPU_MEMORY_EXHAUSTED":
                return ResponseHandler.gpu_memory_error(
                    model=model,
                    request_id=request_id,
                    retry_after=retry_after or 60
                )
            elif error_code == "MODEL_LOAD_FAILED":
                return ResponseHandler.model_load_error(
                    model=model,
                    reason=error_msg,
                    request_id=request_id
                )
            elif "memory" in error_msg.lower() or "oom" in error_msg.lower():
                return ResponseHandler.gpu_memory_error(
                    model=model,
                    request_id=request_id
                )
            elif "load" in error_msg.lower():
                return ResponseHandler.model_load_error(
                    model=model,
                    reason=error_msg,
                    request_id=request_id
                )
            else:
                return ResponseHandler.inference_error(
                    model=model,
                    reason=error_msg,
                    request_id=request_id
                )
        
        # Return standardized success response
        return ResponseHandler.inference_response(
            text=result.get("text", ""),
            model=result.get("model", model),
            tokens_generated=result.get("tokens_generated", 0),
            processing_time=result.get("processing_time", 0.0),
            queue_time=result.get("queue_time", 0.0),
            request_id=request_id
        )
        
    except ModelLoadError as e:
        logger.error(f"Model load error for '{model}': {e}")
        return ResponseHandler.model_load_error(
            model=model,
            reason=str(e),
            request_id=request_id
        )
    except InferenceError as e:
        logger.error(f"Inference error for model '{model}': {e}")
        error_msg = str(e).lower()
        if "memory" in error_msg or "oom" in error_msg or "cuda" in error_msg:
            return ResponseHandler.gpu_memory_error(
                model=model,
                request_id=request_id
            )
        return ResponseHandler.inference_error(
            model=model,
            reason=str(e),
            request_id=request_id
        )
    except InferenceException as e:
        logger.error(f"Inference exception for model '{model}': {e}")
        return e.to_response()
    except Exception as e:
        logger.error(f"Unexpected error during inference: {e}")
        return ResponseHandler.internal_error(
            message=f"Internal server error: {str(e)}",
            request_id=request_id
        )


@app.post("/admin/unload")
async def admin_unload(api_key: str = Depends(verify_api_key)) -> JSONResponse:
    """
    Admin endpoint to unload ALL currently loaded models from Triton.
    
    This clears VRAM by unloading all models directly from Triton,
    regardless of what the scheduler thinks is loaded.
    
    Returns:
        JSON response indicating success or failure
    """
    try:
        unloaded_models = []
        errors = []
        
        # First, unload from scheduler if it has a model tracked
        scheduler_model = model_manager.scheduler.current_model
        if scheduler_model:
            await model_manager.scheduler.unload_model()
            logger.info(f"Admin unload: cleared scheduler state for '{scheduler_model}'")
        
        # Get all loaded models directly from Triton and unload them
        try:
            loaded_models = await model_manager.triton.get_loaded_models()
            logger.info(f"Admin unload: found {len(loaded_models)} models loaded in Triton: {loaded_models}")
            
            for model_name in loaded_models:
                try:
                    await model_manager.triton.unload_model(model_name)
                    unloaded_models.append(model_name)
                    logger.info(f"Admin unload: unloaded '{model_name}' from Triton")
                except Exception as e:
                    errors.append(f"{model_name}: {str(e)}")
                    logger.error(f"Admin unload: failed to unload '{model_name}': {e}")
        except Exception as e:
            errors.append(f"Failed to get loaded models: {str(e)}")
            logger.error(f"Admin unload: failed to get loaded models: {e}")
        
        if errors:
            return JSONResponse(
                status_code=207,  # Multi-Status
                content={
                    "success": len(unloaded_models) > 0,
                    "message": f"Unloaded {len(unloaded_models)} models with {len(errors)} errors",
                    "unloaded_models": unloaded_models,
                    "errors": errors
                }
            )
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": f"Unloaded {len(unloaded_models)} models" if unloaded_models else "No models were loaded",
                "unloaded_models": unloaded_models
            }
        )
            
    except Exception as e:
        logger.error(f"Admin unload error: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Error during unload: {str(e)}"
            }
        )


@app.get("/stats", response_model=StatsResponse)
async def get_stats() -> StatsResponse:
    """
    Get current system statistics.
    
    Returns real-time information about the system state including
    current model, queue depth, and GPU memory usage parsed from
    Triton metrics endpoint (port 8002).
    
    Requirements: 6.1 - Return current loaded model information
    Requirements: 6.2 - Report current queue depth as integer value
    Requirements: 6.3 - Parse Triton metrics from port 8002
    Requirements: 6.4 - Return data in JSON format with specified fields
    Requirements: 6.5 - Return partial data with error indicators on failure
    
    Returns:
        StatsResponse with current_model, queue_depth, gpu_memory fields.
        If metrics collection fails, returns partial data with error field set.
    """
    try:
        stats = await model_manager.get_system_stats()
        
        return StatsResponse(
            current_model=stats.get("current_model"),
            queue_depth=stats.get("queue_depth", 0),
            gpu_memory=stats.get("gpu_memory", "unknown"),
            scheduler_state=stats.get("scheduler_state", "unknown"),
            queue_by_model=stats.get("queue_by_model", {}),
            model_loaded_at=stats.get("model_loaded_at"),
            time_since_last_request=stats.get("time_since_last_request"),
            inference_count=stats.get("inference_count", 0),
            error=stats.get("error")  # Error indicator for partial data (Req 6.5)
        )
        
    except Exception as e:
        logger.error(f"Error collecting stats: {e}")
        # Return partial data with error indicator per Requirements 6.5
        # Even on failure, we return valid JSON with available fields
        return StatsResponse(
            current_model=None,
            queue_depth=0,
            gpu_memory="error",
            scheduler_state="error",
            queue_by_model={},
            error=f"Stats collection failed: {str(e)}"
        )
