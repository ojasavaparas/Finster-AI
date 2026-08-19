"""
LRU Cache Implementation
========================

This module provides a simple LRU (Least Recently Used) cache.

✅ THIS IS ALREADY IMPLEMENTED - You can use it directly in your query() method.

Usage:
    cache = LRUCache(capacity=128)
    
    # Store a value
    cache.set(("tenant", "query", 5), results)
    
    # Retrieve a value (returns None if not found)
    cached = cache.get(("tenant", "query", 5))
    
    # Check if cache hit
    if cached is not None:
        # Use cached results
    else:
        # Compute fresh results
"""

from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, Hashable, Optional, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass
class CacheItem(Generic[V]):
    value: V


class LRUCache(Generic[K, V]):
    """
    A simple LRU (Least Recently Used) cache.
    
    - O(1) get and set operations
    - Automatically evicts least-recently-used items when capacity is exceeded
    - get() returns None if key is not found
    
    Attributes:
        capacity: Maximum number of items to store
    """

    def __init__(self, capacity: int = 128) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._cache: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> Optional[V]:
        """
        Return cached value if present; mark as recently used.
        
        Args:
            key: The cache key to look up
            
        Returns:
            The cached value, or None if not found
        """
        if key not in self._cache:
            return None
        
        # Move to end (most recently used)
        self._cache.move_to_end(key)
        return self._cache[key]

    def set(self, key: K, value: V) -> None:
        """
        Insert or update a cache entry; evict LRU item if over capacity.
        
        Args:
            key: The cache key
            value: The value to cache
        """
        if key in self._cache:
            # Update existing and move to end
            self._cache.move_to_end(key)
            self._cache[key] = value
        else:
            # Insert new
            self._cache[key] = value
            
            # Evict if over capacity
            while len(self._cache) > self.capacity:
                # Remove oldest (first item)
                self._cache.popitem(last=False)
