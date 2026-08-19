"""
Fixed-Window Rate Limiter
=========================

This module provides a per-tenant rate limiter using the fixed-window algorithm.

✅ THIS IS ALREADY IMPLEMENTED - You can use it directly in your query() method.

Usage:
    limiter = FixedWindowRateLimiter(limit=10, window_seconds=60)
    
    result = limiter.allow("tenant-123")
    
    if not result.allowed:
        raise RAGError("RATE_LIMITED", f"Try again in {result.reset_in_seconds}s")
    
    # Proceed with the query...

Rate limit: 10 queries per 60 seconds per tenant.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict


@dataclass
class RateLimitResult:
    """Result of a rate limit check."""
    allowed: bool           # Whether the request is allowed
    remaining: int          # Requests remaining in current window
    reset_in_seconds: int   # Seconds until window resets


class FixedWindowRateLimiter:
    """
    Per-tenant fixed-window rate limiter.
    
    Uses the fixed-window algorithm:
    - Each tenant has a time window (default: 60 seconds)
    - Requests are counted within the window
    - When limit is reached, requests are denied until window resets
    - Window resets after window_seconds have passed
    
    Attributes:
        limit: Maximum requests per window (default: 10)
        window_seconds: Window duration in seconds (default: 60)
        now_fn: Function to get current time (injectable for testing)
    """

    def __init__(
        self, 
        limit: int = 10, 
        window_seconds: int = 60, 
        now_fn: Callable[[], float] | None = None
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self.now_fn = now_fn or __import__("time").time
        
        # Track per-tenant: {tenant_id: {"count": int, "window_start": float}}
        self._windows: Dict[str, Dict[str, float]] = {}

    def allow(self, tenant_id: str) -> RateLimitResult:
        """
        Check if a request is allowed for the given tenant.
        
        Args:
            tenant_id: The tenant making the request
            
        Returns:
            RateLimitResult with allowed status, remaining count, and reset time
        """
        now = self.now_fn()
        
        # Get or create window for tenant
        if tenant_id not in self._windows:
            self._windows[tenant_id] = {"count": 0, "window_start": now}
        
        window = self._windows[tenant_id]
        
        # Check if window has expired and reset if needed
        window_end = window["window_start"] + self.window_seconds
        if now >= window_end:
            # Reset window
            window["count"] = 0
            window["window_start"] = now
        
        # Calculate reset time
        reset_in = int(window["window_start"] + self.window_seconds - now)
        if reset_in < 0:
            reset_in = 0
        
        # Check if under limit
        if window["count"] < self.limit:
            # Allow and increment
            window["count"] += 1
            remaining = self.limit - int(window["count"])
            return RateLimitResult(allowed=True, remaining=remaining, reset_in_seconds=reset_in)
        else:
            # Deny
            return RateLimitResult(allowed=False, remaining=0, reset_in_seconds=reset_in)
