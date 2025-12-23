"""
FastAPI Router for Hyper-Swap Local Inference Station

Provides intelligent request routing, health check coordination,
and system orchestration for the inference system.

Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
Requirements: 7.2 - Return standard JSON responses without streaming
Requirements: 7.3 - Maintain response format consistency across different models
Requirements: 7.4 - Return appropriate HTTP status codes with error details

Pipeline Integration:
- Includes pipeline API routes for document processing jobs
- Integrates pre-load system with warmup for fast model swaps
- Adds prompt cache for tokenization optimization
"""

import asyncio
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
from .pipeline_api import get_pipeline_router, configure_job_manager
from .preload import PreLoadSystem
from .prompt_cache import prompt_cache
from .batch_scheduler import BatchScheduler, batch_scheduler
from .global_batch_queue import global_batch_queue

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

# Default model paths for pre-loading (can be overridden via environment)
DEFAULT_MODEL_PATHS = {
    "llama_bls": Path(os.environ.get("LLAMA_MODEL_PATH", "/models/llama")),
    "mistral_bls": Path(os.environ.get("MISTRAL_MODEL_PATH", "/models/mistral")),
    "phi_bls": Path(os.environ.get("PHI_MODEL_PATH", "/models/phi")),
}

# Global pre-load system instance (initialized in lifespan)
preload_system: Optional[PreLoadSystem] = None


class SystemState:
    """Tracks the current state of the inference system."""
    
    def __init__(self):
        self.warmup_complete: bool = False
        self.ready_for_requests: bool = False
        self.current_model: Optional[str] = None
        self.preload_complete: bool = False
        self.prompt_cache_enabled: bool = True
    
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


# Pipeline callback functions for job manager integration

async def _pipeline_swap_model_callback(model: str) -> bool:
    """
    Callback for pipeline to swap to a different model.
    
    Properly unloads the current model before loading the new one to free VRAM.
    
    Args:
        model: Target model name to swap to
        
    Returns:
        True if swap was successful
    """
    global preload_system
    
    try:
        # Ensure model_manager is initialized
        await model_manager.initialize()
        
        # Check if already loaded
        current = model_manager.current_model
        if current == model:
            logger.info(f"Model '{model}' is already loaded")
            return True
        
        logger.info(f"Pipeline swap: '{current}' -> '{model}'")
        
        # CRITICAL: Unload current model first to free VRAM
        # Only one 8B model fits in VRAM at a time (~30GB needed)
        if current:
            logger.info(f"Unloading current model '{current}' to free VRAM...")
            try:
                # Use model_manager's scheduler which has callbacks set up
                await model_manager.scheduler.unload_model()
                # Give VRAM time to be freed
                await asyncio.sleep(2.0)
            except Exception as e:
                logger.warning(f"Error unloading model: {e}")
        
        # Verify model is pre-loaded in RAM if pre-load system is available
        if preload_system:
            is_in_ram = await preload_system.verify_in_ram(model)
            if not is_in_ram:
                logger.info(f"Model {model} not in RAM, triggering pre-load")
                result = await preload_system.preload(model)
                if not result.success:
                    logger.warning(
                        f"Pre-load failed for {model}: {result.error}. "
                        "Proceeding with degraded performance."
                    )
        
        # Load the new model via model_manager's scheduler (which has callbacks)
        logger.info(f"Loading model '{model}'...")
        success = await model_manager.scheduler.load_model(model)
        
        if success:
            logger.info(f"Model '{model}' loaded successfully")
            return True
        else:
            logger.error(f"Failed to load model '{model}'")
            return False
        
    except Exception as e:
        logger.error(f"Pipeline model swap failed: {e}")
        return False


async def _pipeline_generate_callback(
    model: str,
    prompt: str,
    max_tokens: int = 500,
    temperature: float = 0.7
) -> str:
    """
    Callback for pipeline to generate text from a model.
    
    Integrates with prompt cache for tokenization optimization.
    
    Args:
        model: Target model name
        prompt: Input prompt for generation
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        
    Returns:
        Generated text
    """
    try:
        # Check prompt cache for system prompts (if prompt looks like a system prompt)
        # Note: Full tokenization caching would require tokenizer integration
        # For now, we just track cache stats for monitoring
        if system_state.prompt_cache_enabled:
            # Log cache stats periodically
            stats = prompt_cache.stats()
            if stats.hits + stats.misses > 0 and (stats.hits + stats.misses) % 100 == 0:
                logger.debug(
                    f"Prompt cache stats: {stats.hits} hits, {stats.misses} misses, "
                    f"{stats.hit_rate:.1%} hit rate"
                )
        
        # Submit inference request
        result = await model_manager.submit_request(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            wait_for_result=True
        )
        
        if "error" in result:
            raise Exception(result["error"])
        
        return result.get("text", "")
        
    except Exception as e:
        logger.error(f"Pipeline generate failed: {e}")
        raise


# Batch scheduler callbacks for model-centric processing

async def _batch_load_model_callback(model: str) -> bool:
    """
    Callback for batch scheduler to load a model.
    
    Unloads current model first to free VRAM, then loads the new one.
    """
    global preload_system
    
    try:
        await model_manager.initialize()
        
        current = model_manager.current_model
        if current == model:
            logger.info(f"Batch scheduler: Model '{model}' already loaded")
            return True
        
        logger.info(f"Batch scheduler: Loading model '{model}' (current: '{current}')")
        
        # Unload current model first
        if current:
            logger.info(f"Batch scheduler: Unloading '{current}' to free VRAM...")
            try:
                await model_manager.scheduler.unload_model()
                await asyncio.sleep(2.0)
            except Exception as e:
                logger.warning(f"Batch scheduler: Error unloading model: {e}")
        
        # Pre-load into RAM if available
        if preload_system:
            is_in_ram = await preload_system.verify_in_ram(model)
            if not is_in_ram:
                logger.info(f"Batch scheduler: Pre-loading {model} into RAM")
                await preload_system.preload(model)
        
        # Load the model
        success = await model_manager.scheduler.load_model(model)
        
        if success:
            logger.info(f"Batch scheduler: Model '{model}' loaded successfully")
        else:
            logger.error(f"Batch scheduler: Failed to load model '{model}'")
        
        return success
        
    except Exception as e:
        logger.error(f"Batch scheduler load failed: {e}")
        return False


async def _batch_unload_model_callback() -> bool:
    """Callback for batch scheduler to unload the current model."""
    try:
        await model_manager.initialize()
        current = model_manager.current_model
        
        if not current:
            return True
        
        logger.info(f"Batch scheduler: Unloading model '{current}'")
        success = await model_manager.scheduler.unload_model()
        
        if success:
            await asyncio.sleep(2.0)  # Wait for VRAM to free
        
        return success
        
    except Exception as e:
        logger.error(f"Batch scheduler unload failed: {e}")
        return False


async def _batch_generate_callback(
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float
) -> str:
    """
    Callback for batch scheduler to generate text.
    
    Assumes the model is already loaded by the scheduler.
    """
    try:
        result = await model_manager.submit_request(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            wait_for_result=True
        )
        
        if "error" in result:
            raise Exception(result["error"])
        
        return result.get("text", "")
        
    except Exception as e:
        logger.error(f"Batch generate failed: {e}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle with startup coordination.
    
    Checks warmup completion status on startup and logs system state.
    Initializes the model manager, starts the scheduler, and sets up
    the pre-load system and pipeline configuration.
    """
    global preload_system
    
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
        
        # Clear any models that might be loaded in Triton from previous sessions
        # This ensures we start with a clean slate and don't have VRAM conflicts
        try:
            loaded_models = await model_manager.triton.get_loaded_models()
            if loaded_models:
                logger.info(f"Found {len(loaded_models)} models already loaded in Triton, unloading...")
                for model_name in loaded_models:
                    try:
                        # Unload directly via Triton API (not through scheduler)
                        await model_manager.triton._unload_single_model(model_name)
                        logger.info(f"Unloaded stale model: {model_name}")
                    except Exception as e:
                        logger.warning(f"Failed to unload stale model {model_name}: {e}")
                
                # Wait for GPU memory to be released
                import asyncio
                logger.info("Waiting for GPU memory to be released...")
                await asyncio.sleep(5.0)
        except Exception as e:
            logger.warning(f"Could not check/clear loaded models: {e}")
        
        model_manager.start_scheduler()
        logger.info("Model manager initialized and scheduler started")
    except Exception as e:
        logger.error(f"Failed to initialize model manager: {e}")
    
    # Initialize pre-load system with configured model paths
    try:
        # Filter to only existing model paths
        model_paths = {
            name: path for name, path in DEFAULT_MODEL_PATHS.items()
            if path.exists()
        }
        
        if model_paths:
            preload_system = PreLoadSystem(model_paths)
            # Pre-load all models into RAM at startup
            preload_results = await preload_system.preload_all()
            
            successful = sum(1 for r in preload_results.values() if r.success)
            system_state.preload_complete = successful > 0
            logger.info(
                f"Pre-load system initialized: {successful}/{len(preload_results)} models pre-loaded"
            )
        else:
            logger.info("No model paths found for pre-loading, skipping pre-load system")
    except Exception as e:
        logger.warning(f"Pre-load system initialization failed (non-fatal): {e}")
    
    # Configure pipeline job manager with model operation callbacks
    try:
        configure_job_manager(
            swap_model=_pipeline_swap_model_callback,
            generate=_pipeline_generate_callback
        )
        logger.info("Pipeline job manager configured with model callbacks")
    except Exception as e:
        logger.error(f"Failed to configure pipeline job manager: {e}")
    
    # Configure and start the batch scheduler for model-centric processing
    try:
        batch_scheduler.set_callbacks(
            load_model=_batch_load_model_callback,
            unload_model=_batch_unload_model_callback,
            generate=_batch_generate_callback
        )
        batch_scheduler.start()
        logger.info("Batch scheduler started for model-centric processing")
    except Exception as e:
        logger.error(f"Failed to start batch scheduler: {e}")
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down Hyper-Swap Inference Station router...")
    
    # Stop batch scheduler
    try:
        batch_scheduler.stop()
        logger.info("Batch scheduler stopped")
    except Exception as e:
        logger.error(f"Error stopping batch scheduler: {e}")
    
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

# Include pipeline API routes
app.include_router(get_pipeline_router())


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str
    warmup_complete: bool
    ready_for_requests: bool
    message: str
    preload_complete: bool = False
    prompt_cache_enabled: bool = True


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
            message="System is ready to accept inference requests",
            preload_complete=system_state.preload_complete,
            prompt_cache_enabled=system_state.prompt_cache_enabled
        )
    else:
        # Return 503 Service Unavailable when not ready
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "warmup_complete": False,
                "ready_for_requests": False,
                "message": f"Waiting for warmup completion. Sentinel file not found: {WARMUP_SENTINEL_FILE}",
                "preload_complete": system_state.preload_complete,
                "prompt_cache_enabled": system_state.prompt_cache_enabled
            }
        )


@app.get("/")
async def root():
    """Root endpoint providing basic API information."""
    return {
        "name": "Hyper-Swap Local Inference Station",
        "version": "0.1.0",
        "health_endpoint": "/health",
        "stats_endpoint": "/stats",
        "pipeline_endpoints": {
            "submit_job": "/pipeline/jobs",
            "job_status": "/pipeline/jobs/{job_id}",
            "job_results": "/pipeline/jobs/{job_id}/results"
        }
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


# Pipeline-related admin endpoints

class PreloadStatusResponse(BaseModel):
    """Response model for preload status endpoint."""
    available: bool = Field(..., description="Whether pre-load system is available")
    vmtouch_available: Optional[bool] = Field(default=None, description="Whether vmtouch is installed")
    models: Dict[str, Any] = Field(default_factory=dict, description="Pre-load status by model")


class PromptCacheStatsResponse(BaseModel):
    """Response model for prompt cache stats endpoint."""
    enabled: bool = Field(..., description="Whether prompt cache is enabled")
    hits: int = Field(default=0, description="Cache hits")
    misses: int = Field(default=0, description="Cache misses")
    hit_rate: float = Field(default=0.0, description="Cache hit rate (0.0-1.0)")
    entries: int = Field(default=0, description="Number of cached entries")
    memory_bytes: int = Field(default=0, description="Memory used by cache in bytes")


@app.get("/admin/preload/status", response_model=PreloadStatusResponse)
async def get_preload_status(api_key: str = Depends(verify_api_key)) -> PreloadStatusResponse:
    """
    Get pre-load system status.
    
    Returns information about which models are pre-loaded in RAM.
    
    Returns:
        PreloadStatusResponse with model pre-load status
    """
    global preload_system
    
    if preload_system is None:
        return PreloadStatusResponse(
            available=False,
            vmtouch_available=None,
            models={}
        )
    
    # Get status for all models
    all_status = preload_system.get_all_status()
    models_status = {}
    
    for model, result in all_status.items():
        models_status[model] = {
            "success": result.success,
            "files_locked": result.files_locked,
            "bytes_locked": result.bytes_locked,
            "bytes_locked_gb": round(result.bytes_locked / (1024**3), 2) if result.bytes_locked else 0,
            "error": result.error
        }
    
    return PreloadStatusResponse(
        available=True,
        vmtouch_available=preload_system.vmtouch_available,
        models=models_status
    )


@app.post("/admin/preload/{model}")
async def trigger_preload(
    model: str,
    api_key: str = Depends(verify_api_key)
) -> JSONResponse:
    """
    Trigger pre-loading of a specific model into RAM.
    
    Args:
        model: Model name to pre-load
        
    Returns:
        JSON response with pre-load result
    """
    global preload_system
    
    if preload_system is None:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "message": "Pre-load system not available"
            }
        )
    
    if model not in preload_system.models:
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "message": f"Model '{model}' not configured for pre-loading"
            }
        )
    
    try:
        result = await preload_system.preload(model)
        return JSONResponse(
            status_code=200 if result.success else 500,
            content={
                "success": result.success,
                "model": result.model,
                "files_locked": result.files_locked,
                "bytes_locked": result.bytes_locked,
                "bytes_locked_gb": round(result.bytes_locked / (1024**3), 2) if result.bytes_locked else 0,
                "error": result.error
            }
        )
    except Exception as e:
        logger.error(f"Pre-load trigger failed for {model}: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Pre-load failed: {str(e)}"
            }
        )


@app.get("/admin/cache/stats", response_model=PromptCacheStatsResponse)
async def get_prompt_cache_stats(api_key: str = Depends(verify_api_key)) -> PromptCacheStatsResponse:
    """
    Get prompt cache statistics.
    
    Returns cache hit rate and memory usage information.
    
    Returns:
        PromptCacheStatsResponse with cache statistics
    """
    stats = prompt_cache.stats()
    
    return PromptCacheStatsResponse(
        enabled=system_state.prompt_cache_enabled,
        hits=stats.hits,
        misses=stats.misses,
        hit_rate=stats.hit_rate,
        entries=stats.entries,
        memory_bytes=stats.memory_bytes
    )


@app.post("/admin/cache/clear")
async def clear_prompt_cache(api_key: str = Depends(verify_api_key)) -> JSONResponse:
    """
    Clear the prompt cache.
    
    Returns:
        JSON response confirming cache was cleared
    """
    try:
        stats_before = prompt_cache.stats()
        prompt_cache.clear()
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": "Prompt cache cleared",
                "entries_cleared": stats_before.entries,
                "memory_freed_bytes": stats_before.memory_bytes
            }
        )
    except Exception as e:
        logger.error(f"Failed to clear prompt cache: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Failed to clear cache: {str(e)}"
            }
        )


@app.post("/admin/cache/invalidate/{model}")
async def invalidate_model_cache(
    model: str,
    api_key: str = Depends(verify_api_key)
) -> JSONResponse:
    """
    Invalidate prompt cache entries for a specific model.
    
    Args:
        model: Model name to invalidate cache for
        
    Returns:
        JSON response with number of entries invalidated
    """
    try:
        entries_cleared = prompt_cache.invalidate_model(model)
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": f"Cache invalidated for model '{model}'",
                "entries_cleared": entries_cleared
            }
        )
    except Exception as e:
        logger.error(f"Failed to invalidate cache for {model}: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Failed to invalidate cache: {str(e)}"
            }
        )
