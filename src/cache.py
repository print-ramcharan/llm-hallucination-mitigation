"""Thread-safe LRU/TTL cache backed by cachetools with hit-rate and invalidation telemetry."""

from __future__ import annotations

import os
import threading
import time
from typing import Generic, TypeVar

from cachetools import TTLCache

K = TypeVar("K")
V = TypeVar("V")


def default_cache_max_size() -> int:
    try:
        return max(1, int(os.getenv("CACHE_MAX_SIZE", "2048")))
    except ValueError:
        return 2048


def default_cache_ttl_seconds() -> float:
    try:
        val = float(os.getenv("CACHE_TTL_SECONDS", "300"))
        return val if val > 0 else 300.0
    except ValueError:
        return 300.0


class LruTtlCache(Generic[K, V]):
    """Bounded LRU/TTL cache powered by cachetools.TTLCache."""

    def __init__(self, max_size: int = 1024, ttl_seconds: float = 300.0) -> None:
        if max_size < 1 or ttl_seconds <= 0:
            raise ValueError("max_size and ttl_seconds must be positive")
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: TTLCache[K, V] = TTLCache(
            maxsize=max_size, ttl=ttl_seconds, timer=time.monotonic
        )
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    def get(self, key: K) -> V | None:
        with self._lock:
            self._cache.expire()
            if key in self._cache:
                value = self._cache[key]
                self.hits += 1
                return value
            self.misses += 1
            return None

    def set(self, key: K, value: V) -> None:
        with self._lock:
            self._cache.expire()
            self._cache[key] = value

    def invalidate(self, key: K | None = None) -> int:
        """Invalidate a single key or clear the entire cache when key is None."""
        with self._lock:
            if key is None:
                removed = len(self._cache)
                self._cache.clear()
                self.invalidations += 1
                return removed
            if key in self._cache:
                del self._cache[key]
                self.invalidations += 1
                return 1
            return 0

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.invalidations += 1

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            self._cache.expire()
            total = self.hits + self.misses
            return {
                "entries": len(self._cache),
                "max_size": self.max_size,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
                "invalidations": self.invalidations,
                "ttl_seconds": self.ttl_seconds,
            }
