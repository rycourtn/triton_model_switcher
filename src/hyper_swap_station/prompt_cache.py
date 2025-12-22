"""
System Prompt Cache Module

Caches tokenized system prompts to avoid re-tokenization overhead.
Uses hash-based keys and LRU eviction policy.
"""

from dataclasses import dataclass, field
from collections import OrderedDict
import hashlib
import threading
import time


@dataclass
class CacheStats:
    """Statistics for the system prompt cache."""
    hits: int = 0
    misses: int = 0
    hit_rate: float = 0.0
    entries: int = 0
    memory_bytes: int = 0


@dataclass
class CacheEntry:
    """Internal cache entry with metadata."""
    tokens: list[int]
    model: str
    prompt_hash: str
    size_bytes: int
    last_accessed: float = field(default_factory=time.time)


class SystemPromptCache:
    """
    Cache for tokenized system prompts with LRU eviction.
    
    Stores pre-tokenized prompts keyed by prompt hash + model to avoid
    re-tokenization overhead on repeated prompts.
    """
    
    def __init__(self, max_size_mb: int = 100):
        """
        Initialize the cache.
        
        Args:
            max_size_mb: Maximum cache size in megabytes (default 100)
        """
        if max_size_mb <= 0:
            raise ValueError("max_size_mb must be positive")
        
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._current_size_bytes = 0
        self._hits = 0
        self._misses = 0
        self._lock = threading.RLock()
    
    def _make_key(self, prompt: str, model: str) -> str:
        """
        Create a cache key from prompt and model.
        
        Args:
            prompt: The system prompt text
            model: The model name/identifier
            
        Returns:
            Hash-based key string
        """
        combined = f"{model}:{prompt}"
        return hashlib.sha256(combined.encode('utf-8')).hexdigest()
    
    def _estimate_token_size(self, tokens: list[int]) -> int:
        """
        Estimate memory size of token list in bytes.
        
        Args:
            tokens: List of token IDs
            
        Returns:
            Estimated size in bytes
        """
        # Each int in Python is typically 28 bytes (object overhead)
        # Plus list overhead (~56 bytes) and per-element pointer (8 bytes)
        # For simplicity, estimate 8 bytes per token + 100 bytes overhead
        return len(tokens) * 8 + 100
    
    def get(self, prompt: str, model: str) -> list[int] | None:
        """
        Retrieve cached tokens for a prompt.
        
        Args:
            prompt: The system prompt text
            model: The model name/identifier
            
        Returns:
            Cached token list or None if not cached
        """
        key = self._make_key(prompt, model)
        
        with self._lock:
            if key in self._cache:
                # Move to end (most recently used)
                self._cache.move_to_end(key)
                entry = self._cache[key]
                entry.last_accessed = time.time()
                self._hits += 1
                return entry.tokens.copy()
            else:
                self._misses += 1
                return None
    
    def put(self, prompt: str, model: str, tokens: list[int]) -> None:
        """
        Store tokenized prompt in cache, evicting LRU entries if needed.
        
        Args:
            prompt: The system prompt text
            model: The model name/identifier
            tokens: The tokenized prompt
        """
        key = self._make_key(prompt, model)
        size_bytes = self._estimate_token_size(tokens)
        
        with self._lock:
            # If key already exists, remove old entry first
            if key in self._cache:
                old_entry = self._cache.pop(key)
                self._current_size_bytes -= old_entry.size_bytes
            
            # Evict LRU entries until we have space
            while (self._current_size_bytes + size_bytes > self.max_size_bytes 
                   and self._cache):
                # Pop the oldest (first) item
                _, evicted = self._cache.popitem(last=False)
                self._current_size_bytes -= evicted.size_bytes
            
            # Store new entry
            entry = CacheEntry(
                tokens=tokens.copy(),
                model=model,
                prompt_hash=key,
                size_bytes=size_bytes,
                last_accessed=time.time()
            )
            self._cache[key] = entry
            self._current_size_bytes += size_bytes
    
    def invalidate_model(self, model: str) -> int:
        """
        Clear all cache entries for a specific model.
        
        Args:
            model: The model name/identifier to invalidate
            
        Returns:
            Number of entries cleared
        """
        with self._lock:
            keys_to_remove = [
                key for key, entry in self._cache.items()
                if entry.model == model
            ]
            
            for key in keys_to_remove:
                entry = self._cache.pop(key)
                self._current_size_bytes -= entry.size_bytes
            
            return len(keys_to_remove)
    
    def stats(self) -> CacheStats:
        """
        Get cache statistics.
        
        Returns:
            CacheStats with hit rate and memory usage
        """
        with self._lock:
            total_requests = self._hits + self._misses
            hit_rate = self._hits / total_requests if total_requests > 0 else 0.0
            
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                hit_rate=hit_rate,
                entries=len(self._cache),
                memory_bytes=self._current_size_bytes
            )
    
    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            self._cache.clear()
            self._current_size_bytes = 0
            self._hits = 0
            self._misses = 0


# Module-level singleton instance
prompt_cache = SystemPromptCache()
