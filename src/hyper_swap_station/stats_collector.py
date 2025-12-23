"""
Stats Collection System for Hyper-Swap Local Inference Station

Implements GPU memory parsing from Triton metrics (port 8002),
queue depth monitoring, and current model tracking.

Requirements: 6.1 - Return current loaded model information
Requirements: 6.2 - Report current queue depth as integer value
Requirements: 6.3 - Parse Triton metrics from port 8002
Requirements: 6.4 - Return data in JSON format with specified fields
Requirements: 6.5 - Return partial data with error indicators on failure
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List

import httpx

logger = logging.getLogger(__name__)


@dataclass
class GPUMemoryStats:
    """GPU memory statistics parsed from Triton metrics."""
    used_bytes: Optional[float] = None
    total_bytes: Optional[float] = None
    utilization_percent: Optional[float] = None
    
    @property
    def used_gb(self) -> Optional[float]:
        """Get used memory in GB."""
        if self.used_bytes is not None:
            return self.used_bytes / (1024 ** 3)
        return None
    
    @property
    def total_gb(self) -> Optional[float]:
        """Get total memory in GB."""
        if self.total_bytes is not None:
            return self.total_bytes / (1024 ** 3)
        return None
    
    def to_string(self) -> str:
        """Format GPU memory as human-readable string."""
        if self.used_bytes is None:
            return "unknown"
        
        used = self.used_gb
        if self.total_bytes is not None:
            total = self.total_gb
            return f"{used:.1f}GB / {total:.1f}GB"
        return f"{used:.1f}GB"


@dataclass
class InferenceStats:
    """Inference statistics from Triton metrics."""
    inference_count: int = 0
    inference_exec_count: int = 0
    inference_request_success: int = 0
    inference_request_failure: int = 0


@dataclass
class TritonMetrics:
    """Complete metrics parsed from Triton metrics endpoint."""
    gpu_memory: GPUMemoryStats = field(default_factory=GPUMemoryStats)
    inference: InferenceStats = field(default_factory=InferenceStats)
    raw_metrics: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None
    collected_at: datetime = field(default_factory=datetime.now)


@dataclass 
class SystemStats:
    """
    Complete system statistics.
    
    Requirements: 6.1 - Return current loaded model information
    Requirements: 6.2 - Report current queue depth as integer value
    Requirements: 6.4 - Return data in JSON format with specified fields
    """
    current_model: Optional[str] = None
    queue_depth: int = 0
    gpu_memory: str = "unknown"
    scheduler_state: str = "unknown"
    queue_by_model: Dict[str, int] = field(default_factory=dict)
    model_loaded_at: Optional[str] = None
    time_since_last_request: Optional[float] = None
    inference_count: int = 0
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "current_model": self.current_model,
            "queue_depth": self.queue_depth,
            "gpu_memory": self.gpu_memory,
            "scheduler_state": self.scheduler_state,
            "queue_by_model": self.queue_by_model,
            "model_loaded_at": self.model_loaded_at,
            "time_since_last_request": self.time_since_last_request,
            "inference_count": self.inference_count,
            "error": self.error,
        }


class StatsCollector:
    """
    Collects and aggregates system statistics from various sources.
    
    Implements:
    - GPU memory parsing from Triton metrics (port 8002)
    - Queue depth monitoring
    - Current model tracking
    
    Requirements: 6.1 - Return current loaded model information
    Requirements: 6.2 - Report current queue depth as integer value
    Requirements: 6.3 - Parse Triton metrics from port 8002
    Requirements: 6.4 - Return data in JSON format with specified fields
    Requirements: 6.5 - Return partial data with error indicators on failure
    """
    
    def __init__(
        self,
        triton_host: str = "localhost",
        metrics_port: int = 8002,
        timeout_seconds: float = 1_000_000_000.0
    ):
        self._triton_host = triton_host
        self._metrics_port = metrics_port
        self._timeout = timeout_seconds
        self._metrics_url = f"http://{triton_host}:{metrics_port}/metrics"
        
        # Cache for last successful metrics
        self._last_metrics: Optional[TritonMetrics] = None
    
    @property
    def metrics_url(self) -> str:
        """Get the Triton metrics endpoint URL."""
        return self._metrics_url
    
    async def fetch_triton_metrics(self) -> TritonMetrics:
        """
        Fetch and parse metrics from Triton metrics endpoint (port 8002).
        
        Requirements: 6.3 - Parse Triton metrics from port 8002
        Requirements: 6.5 - Return partial data with error indicators on failure
        
        Returns:
            TritonMetrics with parsed GPU memory and inference stats
        """
        metrics = TritonMetrics()
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    self._metrics_url,
                    timeout=self._timeout
                )
                response.raise_for_status()
                
                raw_text = response.text
                metrics = self._parse_prometheus_metrics(raw_text)
                self._last_metrics = metrics
                
        except httpx.ConnectError as e:
            logger.warning(f"Cannot connect to Triton metrics endpoint: {e}")
            metrics.error = f"Connection failed: {e}"
        except httpx.TimeoutException as e:
            logger.warning(f"Timeout fetching Triton metrics: {e}")
            metrics.error = f"Timeout: {e}"
        except httpx.HTTPStatusError as e:
            logger.warning(f"HTTP error fetching Triton metrics: {e}")
            metrics.error = f"HTTP error {e.response.status_code}"
        except Exception as e:
            logger.error(f"Unexpected error fetching Triton metrics: {e}")
            metrics.error = str(e)
        
        return metrics
    
    def _parse_prometheus_metrics(self, metrics_text: str) -> TritonMetrics:
        """
        Parse Prometheus-format metrics from Triton.
        
        Requirements: 6.3 - Parse Triton metrics from port 8002
        
        Args:
            metrics_text: Raw Prometheus metrics text
            
        Returns:
            TritonMetrics with parsed values
        """
        metrics = TritonMetrics()
        gpu_memory = GPUMemoryStats()
        inference = InferenceStats()
        
        for line in metrics_text.split("\n"):
            line = line.strip()
            
            # Skip comments and empty lines
            if line.startswith("#") or not line:
                continue
            
            try:
                # Parse GPU memory metrics
                if "nv_gpu_memory_used_bytes" in line:
                    value = self._extract_metric_value(line)
                    if value is not None:
                        gpu_memory.used_bytes = value
                        metrics.raw_metrics["gpu_memory_used_bytes"] = value
                
                elif "nv_gpu_memory_total_bytes" in line:
                    value = self._extract_metric_value(line)
                    if value is not None:
                        gpu_memory.total_bytes = value
                        metrics.raw_metrics["gpu_memory_total_bytes"] = value
                
                elif "nv_gpu_utilization" in line:
                    value = self._extract_metric_value(line)
                    if value is not None:
                        gpu_memory.utilization_percent = value
                        metrics.raw_metrics["gpu_utilization"] = value
                
                # Parse inference metrics
                elif "nv_inference_count{" in line or line.startswith("nv_inference_count "):
                    value = self._extract_metric_value(line)
                    if value is not None:
                        inference.inference_count += int(value)
                        metrics.raw_metrics["inference_count"] = inference.inference_count
                
                elif "nv_inference_exec_count{" in line or line.startswith("nv_inference_exec_count "):
                    value = self._extract_metric_value(line)
                    if value is not None:
                        inference.inference_exec_count += int(value)
                
                elif "nv_inference_request_success{" in line:
                    value = self._extract_metric_value(line)
                    if value is not None:
                        inference.inference_request_success += int(value)
                
                elif "nv_inference_request_failure{" in line:
                    value = self._extract_metric_value(line)
                    if value is not None:
                        inference.inference_request_failure += int(value)
                        
            except (ValueError, IndexError) as e:
                logger.debug(f"Failed to parse metric line: {line}, error: {e}")
                continue
        
        # Calculate utilization if we have both used and total
        if gpu_memory.used_bytes and gpu_memory.total_bytes:
            gpu_memory.utilization_percent = (
                gpu_memory.used_bytes / gpu_memory.total_bytes
            ) * 100
        
        metrics.gpu_memory = gpu_memory
        metrics.inference = inference
        metrics.collected_at = datetime.now()
        
        return metrics
    
    def _extract_metric_value(self, line: str) -> Optional[float]:
        """
        Extract the numeric value from a Prometheus metric line.
        
        Handles formats like:
        - metric_name 123.45
        - metric_name{label="value"} 123.45
        
        Args:
            line: A single line from Prometheus metrics
            
        Returns:
            The numeric value, or None if parsing fails
        """
        # Split on whitespace and get the last element (the value)
        parts = line.split()
        if len(parts) >= 2:
            try:
                return float(parts[-1])
            except ValueError:
                pass
        
        # Try regex for more complex formats
        match = re.search(r'}\s+([\d.eE+-]+)$', line)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass
        
        return None
    
    async def collect_stats(
        self,
        current_model: Optional[str] = None,
        queue_depth: int = 0,
        queue_by_model: Optional[Dict[str, int]] = None,
        scheduler_state: str = "unknown",
        model_loaded_at: Optional[datetime] = None,
        last_request_at: Optional[datetime] = None
    ) -> SystemStats:
        """
        Collect complete system statistics.
        
        Requirements: 6.1 - Return current loaded model information
        Requirements: 6.2 - Report current queue depth as integer value
        Requirements: 6.4 - Return data in JSON format with specified fields
        Requirements: 6.5 - Return partial data with error indicators on failure
        
        Args:
            current_model: Currently loaded model name
            queue_depth: Total queue depth
            queue_by_model: Queue depth broken down by model
            scheduler_state: Current scheduler state
            model_loaded_at: When the current model was loaded
            last_request_at: When the last request was processed
            
        Returns:
            SystemStats with all collected information
        """
        stats = SystemStats(
            current_model=current_model,
            queue_depth=queue_depth,
            queue_by_model=queue_by_model or {},
            scheduler_state=scheduler_state,
        )
        
        # Add model timing info
        if model_loaded_at:
            stats.model_loaded_at = model_loaded_at.isoformat()
        
        if last_request_at:
            stats.time_since_last_request = (
                datetime.now() - last_request_at
            ).total_seconds()
        
        # Fetch GPU metrics from Triton
        triton_metrics = await self.fetch_triton_metrics()
        
        if triton_metrics.error:
            stats.gpu_memory = "error"
            stats.error = triton_metrics.error
        else:
            stats.gpu_memory = triton_metrics.gpu_memory.to_string()
            stats.inference_count = triton_metrics.inference.inference_count
        
        return stats
    
    def get_last_metrics(self) -> Optional[TritonMetrics]:
        """Get the last successfully fetched metrics."""
        return self._last_metrics


# Global stats collector instance
stats_collector = StatsCollector()
