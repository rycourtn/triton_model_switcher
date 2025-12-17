"""
Tests for the Stats Collection System.

Requirements: 6.1 - Return current loaded model information
Requirements: 6.2 - Report current queue depth as integer value
Requirements: 6.3 - Parse Triton metrics from port 8002
Requirements: 6.4 - Return data in JSON format with specified fields
Requirements: 6.5 - Return partial data with error indicators on failure
"""

import pytest
from datetime import datetime

from hyper_swap_station.stats_collector import (
    StatsCollector,
    SystemStats,
    TritonMetrics,
    GPUMemoryStats,
    InferenceStats,
)


class TestGPUMemoryStats:
    """Tests for GPUMemoryStats dataclass."""
    
    def test_used_gb_calculation(self):
        """Test conversion from bytes to GB."""
        stats = GPUMemoryStats(used_bytes=8 * (1024 ** 3))  # 8 GB
        assert stats.used_gb == pytest.approx(8.0)
    
    def test_total_gb_calculation(self):
        """Test total memory conversion."""
        stats = GPUMemoryStats(total_bytes=24 * (1024 ** 3))  # 24 GB
        assert stats.total_gb == pytest.approx(24.0)
    
    def test_to_string_with_both_values(self):
        """Test string formatting with used and total."""
        stats = GPUMemoryStats(
            used_bytes=8 * (1024 ** 3),
            total_bytes=24 * (1024 ** 3)
        )
        assert stats.to_string() == "8.0GB / 24.0GB"
    
    def test_to_string_with_only_used(self):
        """Test string formatting with only used value."""
        stats = GPUMemoryStats(used_bytes=8 * (1024 ** 3))
        assert stats.to_string() == "8.0GB"
    
    def test_to_string_unknown(self):
        """Test string formatting when no data available."""
        stats = GPUMemoryStats()
        assert stats.to_string() == "unknown"


class TestSystemStats:
    """Tests for SystemStats dataclass."""
    
    def test_to_dict_contains_required_fields(self):
        """
        Test that to_dict returns all required fields.
        
        Requirements: 6.1, 6.2, 6.4 - JSON format with specified fields
        """
        stats = SystemStats(
            current_model="llama-3-8b",
            queue_depth=5,
            gpu_memory="8.0GB / 24.0GB"
        )
        result = stats.to_dict()
        
        # Verify required fields exist
        assert "current_model" in result
        assert "queue_depth" in result
        assert "gpu_memory" in result
        
        # Verify values
        assert result["current_model"] == "llama-3-8b"
        assert result["queue_depth"] == 5
        assert result["gpu_memory"] == "8.0GB / 24.0GB"
    
    def test_to_dict_with_error_indicator(self):
        """
        Test that error field is included for partial data.
        
        Requirements: 6.5 - Return partial data with error indicators
        """
        stats = SystemStats(
            current_model=None,
            queue_depth=0,
            gpu_memory="error",
            error="Connection failed"
        )
        result = stats.to_dict()
        
        assert result["error"] == "Connection failed"
        assert result["gpu_memory"] == "error"


class TestStatsCollectorMetricsParsing:
    """Tests for Prometheus metrics parsing."""
    
    def test_parse_gpu_memory_metrics(self):
        """
        Test parsing GPU memory from Prometheus format.
        
        Requirements: 6.3 - Parse Triton metrics from port 8002
        """
        collector = StatsCollector()
        
        metrics_text = """
# HELP nv_gpu_memory_used_bytes GPU memory used
# TYPE nv_gpu_memory_used_bytes gauge
nv_gpu_memory_used_bytes{gpu_uuid="GPU-123"} 8589934592
# HELP nv_gpu_memory_total_bytes GPU memory total
# TYPE nv_gpu_memory_total_bytes gauge
nv_gpu_memory_total_bytes{gpu_uuid="GPU-123"} 25769803776
"""
        
        result = collector._parse_prometheus_metrics(metrics_text)
        
        assert result.gpu_memory.used_bytes == 8589934592
        assert result.gpu_memory.total_bytes == 25769803776
        assert result.gpu_memory.used_gb == pytest.approx(8.0, rel=0.01)
    
    def test_parse_inference_count_metrics(self):
        """Test parsing inference count from Prometheus format."""
        collector = StatsCollector()
        
        metrics_text = """
# HELP nv_inference_count Total inference count
# TYPE nv_inference_count counter
nv_inference_count{model="llama",version="1"} 150
nv_inference_count{model="mistral",version="1"} 50
"""
        
        result = collector._parse_prometheus_metrics(metrics_text)
        
        # Should sum all inference counts
        assert result.inference.inference_count == 200
    
    def test_parse_empty_metrics(self):
        """Test parsing empty metrics returns defaults."""
        collector = StatsCollector()
        
        result = collector._parse_prometheus_metrics("")
        
        assert result.gpu_memory.used_bytes is None
        assert result.gpu_memory.total_bytes is None
        assert result.inference.inference_count == 0
    
    def test_extract_metric_value_simple(self):
        """Test extracting value from simple metric line."""
        collector = StatsCollector()
        
        value = collector._extract_metric_value("nv_gpu_memory_used_bytes 8589934592")
        assert value == 8589934592
    
    def test_extract_metric_value_with_labels(self):
        """Test extracting value from metric line with labels."""
        collector = StatsCollector()
        
        value = collector._extract_metric_value(
            'nv_gpu_memory_used_bytes{gpu_uuid="GPU-123"} 8589934592'
        )
        assert value == 8589934592


class TestStatsCollectorCollectStats:
    """Tests for the collect_stats method."""
    
    @pytest.mark.asyncio
    async def test_collect_stats_returns_system_stats(self):
        """
        Test that collect_stats returns SystemStats with provided values.
        
        Requirements: 6.1, 6.2 - Return current model and queue depth
        """
        collector = StatsCollector()
        
        stats = await collector.collect_stats(
            current_model="llama-3-8b",
            queue_depth=10,
            queue_by_model={"llama-3-8b": 7, "mistral-7b": 3},
            scheduler_state="processing"
        )
        
        assert isinstance(stats, SystemStats)
        assert stats.current_model == "llama-3-8b"
        assert stats.queue_depth == 10
        assert stats.queue_by_model == {"llama-3-8b": 7, "mistral-7b": 3}
        assert stats.scheduler_state == "processing"
    
    @pytest.mark.asyncio
    async def test_collect_stats_handles_connection_error(self):
        """
        Test that collect_stats handles Triton connection errors gracefully.
        
        Requirements: 6.5 - Return partial data with error indicators
        """
        # Use a non-existent port to trigger connection error
        collector = StatsCollector(metrics_port=59999)
        
        stats = await collector.collect_stats(
            current_model="llama-3-8b",
            queue_depth=5
        )
        
        # Should still return stats with error indicator
        assert stats.current_model == "llama-3-8b"
        assert stats.queue_depth == 5
        assert stats.gpu_memory == "error"
        assert stats.error is not None
    
    @pytest.mark.asyncio
    async def test_collect_stats_with_model_timing(self):
        """Test that model timing info is included."""
        collector = StatsCollector()
        
        loaded_at = datetime(2025, 1, 1, 12, 0, 0)
        last_request = datetime(2025, 1, 1, 12, 30, 0)
        
        stats = await collector.collect_stats(
            current_model="llama-3-8b",
            queue_depth=0,
            model_loaded_at=loaded_at,
            last_request_at=last_request
        )
        
        assert stats.model_loaded_at == loaded_at.isoformat()
        assert stats.time_since_last_request is not None
