"""
Triton API Client for Hyper-Swap Local Inference Station

Implements model loading/unloading via Triton Python client management API,
request forwarding to /v2/models/{model}/generate endpoint, and response
standardization with built-in connection pooling and error parsing.

Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
Requirements: 7.2 - Return standard JSON responses without streaming
Requirements: 7.3 - Maintain response format consistency across different models
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List

import httpx
import tritonclient.http.aio as httpclient
from tritonclient.utils import InferenceServerException

logger = logging.getLogger(__name__)


@dataclass
class TritonClientConfig:
    """Configuration for the Triton API client."""
    # Triton server connection settings
    host: str = "localhost"
    http_port: int = 8000
    grpc_port: int = 8001
    metrics_port: int = 8002
    
    # Connection pool settings
    max_connections: int = 10
    timeout_seconds: float = 300.0  # 5 minutes for inference
    
    # Retry settings
    max_retries: int = 3
    retry_delay_seconds: float = 1.0


@dataclass
class InferenceResult:
    """
    Standardized inference result format.
    
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    """
    text: str
    model: str
    tokens_generated: int
    processing_time: float
    queue_time: float = 0.0
    request_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "text": self.text,
            "model": self.model,
            "tokens_generated": self.tokens_generated,
            "processing_time": self.processing_time,
            "queue_time": self.queue_time,
            "request_id": self.request_id
        }


@dataclass
class ModelStatus:
    """Status information for a model."""
    name: str
    ready: bool
    state: str  # READY, LOADING, UNLOADING, UNAVAILABLE
    reason: Optional[str] = None


class TritonClientError(Exception):
    """Base exception for Triton client errors."""
    pass


class ModelLoadError(TritonClientError):
    """Error loading a model."""
    pass


class ModelUnloadError(TritonClientError):
    """Error unloading a model."""
    pass


class InferenceError(TritonClientError):
    """Error during inference."""
    pass


class TritonClient:
    """
    Triton Inference Server client with model management and inference capabilities.
    
    Provides:
    - Model loading/unloading via management API
    - Request forwarding to /v2/models/{model}/generate endpoint
    - Response standardization with consistent format
    - Built-in connection pooling via httpx
    - Error parsing and handling
    
    Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
    Requirements: 7.2 - Return standard JSON responses without streaming
    Requirements: 7.3 - Maintain response format consistency across different models
    """
    
    def __init__(self, config: Optional[TritonClientConfig] = None):
        self._config = config or TritonClientConfig()
        self._http_client: Optional[httpx.AsyncClient] = None
        self._triton_client: Optional[httpclient.InferenceServerClient] = None
        self._lock = asyncio.Lock()
        self._initialized = False
    
    @property
    def config(self) -> TritonClientConfig:
        """Get client configuration."""
        return self._config
    
    @property
    def base_url(self) -> str:
        """Get the base URL for Triton HTTP API."""
        return f"http://{self._config.host}:{self._config.http_port}"
    
    @property
    def metrics_url(self) -> str:
        """Get the URL for Triton metrics endpoint."""
        return f"http://{self._config.host}:{self._config.metrics_port}/metrics"
    
    async def initialize(self) -> None:
        """
        Initialize the client connections.
        
        Sets up connection pooling for HTTP requests.
        """
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            # Create httpx client with connection pooling
            self._http_client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self._config.timeout_seconds),
                limits=httpx.Limits(
                    max_connections=self._config.max_connections,
                    max_keepalive_connections=self._config.max_connections
                )
            )
            
            # Create tritonclient for management operations
            self._triton_client = httpclient.InferenceServerClient(
                url=f"{self._config.host}:{self._config.http_port}",
                verbose=False
            )
            
            self._initialized = True
            logger.info(f"Triton client initialized, connecting to {self.base_url}")
    
    async def close(self) -> None:
        """Close client connections."""
        async with self._lock:
            if self._http_client:
                await self._http_client.aclose()
                self._http_client = None
            
            if self._triton_client:
                await self._triton_client.close()
                self._triton_client = None
            
            self._initialized = False
            logger.info("Triton client closed")
    
    async def __aenter__(self) -> "TritonClient":
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
    
    async def is_server_live(self) -> bool:
        """Check if Triton server is live."""
        await self.initialize()
        try:
            return await self._triton_client.is_server_live()
        except Exception as e:
            logger.warning(f"Server liveness check failed: {e}")
            return False
    
    async def is_server_ready(self) -> bool:
        """Check if Triton server is ready to accept requests."""
        await self.initialize()
        try:
            return await self._triton_client.is_server_ready()
        except Exception as e:
            logger.warning(f"Server readiness check failed: {e}")
            return False
    
    async def get_model_status(self, model_name: str) -> ModelStatus:
        """
        Get the status of a specific model.
        
        Args:
            model_name: Name of the model to check
            
        Returns:
            ModelStatus with current state information
        """
        await self.initialize()
        try:
            is_ready = await self._triton_client.is_model_ready(model_name)
            
            if is_ready:
                return ModelStatus(
                    name=model_name,
                    ready=True,
                    state="READY"
                )
            else:
                return ModelStatus(
                    name=model_name,
                    ready=False,
                    state="UNAVAILABLE"
                )
        except InferenceServerException as e:
            return ModelStatus(
                name=model_name,
                ready=False,
                state="UNAVAILABLE",
                reason=str(e)
            )
    
    async def load_model(self, model_name: str) -> bool:
        """
        Load a model into Triton server.
        
        Uses the Triton management API to explicitly load a model.
        Checks GPU memory availability before attempting to load.
        
        Args:
            model_name: Name of the model to load
            
        Returns:
            True if model was loaded successfully
            
        Raises:
            ModelLoadError: If model loading fails
        """
        await self.initialize()
        
        # Pre-load check: verify GPU memory is available
        metrics = await self.get_metrics()
        gpu_mem_used = metrics.get("gpu_memory_used", 0)
        gpu_mem_total = metrics.get("gpu_memory_total", 0)
        
        if gpu_mem_used and gpu_mem_total:
            used_gb = gpu_mem_used / (1024**3)
            total_gb = gpu_mem_total / (1024**3)
            free_gb = total_gb - used_gb
            logger.info(f"GPU memory before load: {used_gb:.2f} GB used / {total_gb:.2f} GB total ({free_gb:.2f} GB free)")
            
            # TRT-LLM 8B models need ~15-20GB, warn if less than 20GB free
            if free_gb < 20:
                logger.warning(f"Low GPU memory ({free_gb:.2f} GB free). Model load may fail.")
                # Wait a bit more for memory to be released
                logger.info("Waiting additional 5 seconds for GPU memory cleanup...")
                await asyncio.sleep(5.0)
                
                # Re-check
                metrics = await self.get_metrics()
                gpu_mem_used = metrics.get("gpu_memory_used", 0)
                if gpu_mem_used:
                    free_gb = (gpu_mem_total - gpu_mem_used) / (1024**3)
                    logger.info(f"GPU memory after wait: {free_gb:.2f} GB free")
        
        logger.info(f"Loading model '{model_name}' via Triton management API")
        
        try:
            await self._triton_client.load_model(model_name)
            
            # Wait for model to be ready with retries
            for attempt in range(self._config.max_retries * 10):  # More attempts for loading
                status = await self.get_model_status(model_name)
                if status.ready:
                    logger.info(f"Model '{model_name}' loaded and ready")
                    return True
                await asyncio.sleep(self._config.retry_delay_seconds)
            
            raise ModelLoadError(f"Model '{model_name}' did not become ready after loading")
            
        except InferenceServerException as e:
            error_msg = f"Failed to load model '{model_name}': {e}"
            logger.error(error_msg)
            raise ModelLoadError(error_msg) from e
    
    async def unload_model(self, model_name: str) -> bool:
        """
        Unload a model from Triton server.
        
        Uses the Triton management API to explicitly unload a model,
        freeing GPU VRAM. Waits for GPU memory to actually be freed
        before returning.
        
        Args:
            model_name: Name of the model to unload
            
        Returns:
            True if model was unloaded successfully
            
        Raises:
            ModelUnloadError: If model unloading fails
        """
        await self.initialize()
        logger.info(f"Unloading model '{model_name}' via Triton management API")
        
        # Get initial GPU memory usage before unload
        initial_metrics = await self.get_metrics()
        initial_gpu_mem = initial_metrics.get("gpu_memory_used", 0)
        logger.info(f"GPU memory before unload: {initial_gpu_mem / (1024**3):.2f} GB")
        
        try:
            await self._triton_client.unload_model(model_name)
            
            # Phase 1: Wait for model to report as not ready
            max_unload_retries = 30
            for attempt in range(max_unload_retries):
                status = await self.get_model_status(model_name)
                if not status.ready:
                    logger.info(f"Model '{model_name}' reported unloaded after {attempt + 1} checks")
                    break
                await asyncio.sleep(1.0)
            else:
                raise ModelUnloadError(f"Model '{model_name}' still ready after unload request")
            
            # Phase 2: Wait for GPU memory to actually be freed
            # TRT-LLM models can take several seconds to release VRAM
            logger.info("Waiting for GPU memory to be released...")
            max_memory_wait = 30  # Up to 30 seconds for VRAM release
            memory_threshold = 5 * 1024**3  # Consider freed if < 5GB used
            
            for attempt in range(max_memory_wait):
                await asyncio.sleep(1.0)
                metrics = await self.get_metrics()
                current_gpu_mem = metrics.get("gpu_memory_used", 0)
                
                if current_gpu_mem is not None:
                    logger.debug(f"GPU memory check {attempt + 1}: {current_gpu_mem / (1024**3):.2f} GB")
                    
                    # Check if memory dropped significantly or is below threshold
                    if current_gpu_mem < memory_threshold:
                        logger.info(f"GPU memory released: {current_gpu_mem / (1024**3):.2f} GB")
                        return True
                    
                    # Also check if memory dropped by at least 50% from initial
                    if initial_gpu_mem > 0 and current_gpu_mem < (initial_gpu_mem * 0.5):
                        logger.info(f"GPU memory dropped significantly: {current_gpu_mem / (1024**3):.2f} GB")
                        return True
            
            # If we get here, memory didn't drop as expected but model is unloaded
            logger.warning(f"GPU memory may not be fully released, but model is unloaded")
            return True
            
        except InferenceServerException as e:
            error_msg = f"Failed to unload model '{model_name}': {e}"
            logger.error(error_msg)
            raise ModelUnloadError(error_msg) from e
    
    async def get_loaded_models(self) -> List[str]:
        """
        Get list of currently loaded models.
        
        Returns:
            List of model names that are currently loaded and ready
        """
        await self.initialize()
        try:
            repo_index = await self._triton_client.get_model_repository_index()
            loaded_models = []
            
            for model_info in repo_index:
                model_name = model_info.get("name", "")
                if model_name:
                    status = await self.get_model_status(model_name)
                    if status.ready:
                        loaded_models.append(model_name)
            
            return loaded_models
        except Exception as e:
            logger.warning(f"Failed to get loaded models: {e}")
            return []
    
    def _parse_vllm_response(self, response_data: Dict[str, Any], model: str) -> InferenceResult:
        """
        Parse vLLM backend response into standardized format.
        
        Requirements: 7.2 - Return standard JSON responses without streaming
        Requirements: 7.3 - Maintain response format consistency across different models
        
        Args:
            response_data: Raw response from Triton/vLLM
            model: Model name for the response
            
        Returns:
            Standardized InferenceResult
        """
        # vLLM response format typically includes:
        # - text_output: generated text
        # - outputs: list of output objects with text and token info
        
        text = ""
        tokens_generated = 0
        
        # Handle different response formats from vLLM
        if "text_output" in response_data:
            text = response_data["text_output"]
        elif "outputs" in response_data and response_data["outputs"]:
            outputs = response_data["outputs"]
            if isinstance(outputs, list) and len(outputs) > 0:
                first_output = outputs[0]
                if isinstance(first_output, dict):
                    text = first_output.get("text", "")
                    tokens_generated = len(first_output.get("token_ids", []))
                else:
                    text = str(first_output)
        elif "generated_text" in response_data:
            text = response_data["generated_text"]
        
        # Try to get token count from various fields
        if tokens_generated == 0:
            if "num_output_tokens" in response_data:
                tokens_generated = response_data["num_output_tokens"]
            elif "usage" in response_data:
                tokens_generated = response_data["usage"].get("completion_tokens", 0)
        
        return InferenceResult(
            text=text,
            model=model,
            tokens_generated=tokens_generated,
            processing_time=0.0  # Will be set by caller
        )
    
    async def generate(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        request_id: Optional[str] = None,
        queue_time: float = 0.0
    ) -> InferenceResult:
        """
        Send an inference request to Triton's generate endpoint.
        
        Requirements: 7.1 - Forward requests to Triton's /v2/models/{model}/generate endpoint
        Requirements: 7.2 - Return standard JSON responses without streaming
        Requirements: 7.3 - Maintain response format consistency across different models
        
        Args:
            model: Target model name
            prompt: Input prompt for generation
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            request_id: Optional request identifier
            queue_time: Time spent in queue (for response metadata)
            
        Returns:
            Standardized InferenceResult
            
        Raises:
            InferenceError: If inference fails
        """
        await self.initialize()
        
        start_time = time.time()
        endpoint = f"/v2/models/{model}/generate"
        
        # Prepare request payload for vLLM backend
        payload = {
            "text_input": prompt,
            "parameters": {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False  # Requirements 7.2: no streaming
            }
        }
        
        logger.debug(f"Sending inference request to {endpoint} for model '{model}'")
        
        try:
            response = await self._http_client.post(endpoint, json=payload)
            response.raise_for_status()
            
            response_data = response.json()
            processing_time = time.time() - start_time
            
            # Parse and standardize response
            result = self._parse_vllm_response(response_data, model)
            result.processing_time = processing_time
            result.queue_time = queue_time
            result.request_id = request_id
            
            logger.info(
                f"Inference completed for model '{model}': "
                f"{result.tokens_generated} tokens in {processing_time:.2f}s"
            )
            
            return result
            
        except httpx.HTTPStatusError as e:
            error_msg = f"Inference request failed with status {e.response.status_code}: {e.response.text}"
            logger.error(error_msg)
            raise InferenceError(error_msg) from e
        except httpx.RequestError as e:
            error_msg = f"Inference request failed: {e}"
            logger.error(error_msg)
            raise InferenceError(error_msg) from e
        except Exception as e:
            error_msg = f"Unexpected error during inference: {e}"
            logger.error(error_msg)
            raise InferenceError(error_msg) from e
    
    async def get_metrics(self) -> Dict[str, Any]:
        """
        Fetch metrics from Triton metrics endpoint.
        
        Returns:
            Dictionary with parsed metrics including GPU memory usage
        """
        await self.initialize()
        
        try:
            # Use a separate client for metrics since it's a different port
            async with httpx.AsyncClient() as client:
                response = await client.get(self.metrics_url, timeout=10.0)
                response.raise_for_status()
                
                # Parse Prometheus-format metrics
                metrics_text = response.text
                return self._parse_prometheus_metrics(metrics_text)
                
        except Exception as e:
            logger.warning(f"Failed to fetch metrics: {e}")
            return {"error": str(e)}
    
    def _parse_prometheus_metrics(self, metrics_text: str) -> Dict[str, Any]:
        """
        Parse Prometheus-format metrics from Triton.
        
        Args:
            metrics_text: Raw Prometheus metrics text
            
        Returns:
            Dictionary with parsed metrics
        """
        metrics = {
            "gpu_memory_used": None,
            "gpu_memory_total": None,
            "inference_count": 0,
            "inference_exec_count": 0
        }
        
        for line in metrics_text.split("\n"):
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            
            # Parse GPU memory metrics
            if "nv_gpu_memory_used_bytes" in line:
                try:
                    value = float(line.split()[-1])
                    metrics["gpu_memory_used"] = value
                except (ValueError, IndexError):
                    pass
            elif "nv_gpu_memory_total_bytes" in line:
                try:
                    value = float(line.split()[-1])
                    metrics["gpu_memory_total"] = value
                except (ValueError, IndexError):
                    pass
            elif "nv_inference_count" in line:
                try:
                    value = int(float(line.split()[-1]))
                    metrics["inference_count"] = value
                except (ValueError, IndexError):
                    pass
        
        # Calculate GPU memory as human-readable string
        if metrics["gpu_memory_used"] is not None:
            used_gb = metrics["gpu_memory_used"] / (1024**3)
            if metrics["gpu_memory_total"] is not None:
                total_gb = metrics["gpu_memory_total"] / (1024**3)
                metrics["gpu_memory"] = f"{used_gb:.1f}GB / {total_gb:.1f}GB"
            else:
                metrics["gpu_memory"] = f"{used_gb:.1f}GB"
        
        return metrics


# Global client instance
triton_client = TritonClient()
