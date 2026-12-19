"""Predictor registry: thread-safe LRU cache of live model predictors.

Loading a transformer is expensive (seconds to minutes). The registry keeps a
bounded set of live predictors keyed by "engine key" (variant + settings that
affect weights). Least-recently-used entries are evicted — and their memory
freed — when the cache is full or entries idle past the configured TTL.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from django.conf import settings

logger = logging.getLogger("yemeni.engine")


@dataclass
class CacheEntry:
    """One live predictor with its usage bookkeeping."""

    key: str
    predictor: Any
    last_used: float = field(default_factory=time.monotonic)
    load_seconds: float = 0.0
    uses: int = 0

    def touch(self) -> None:
        self.last_used = time.monotonic()
        self.uses += 1


class PredictorRegistry:
    """Bounded LRU cache of loaded predictors with idle eviction."""

    def __init__(self, max_entries: int, idle_ttl_seconds: int) -> None:
        self._max_entries = max(1, max_entries)
        self._idle_ttl = max(0, idle_ttl_seconds)
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._loaders: dict[str, Callable[[], Any]] = {}

    # ------------------------------------------------------------------ lookup
    def get(self, key: str) -> Any | None:
        """Return the live predictor for ``key`` or None; refreshes recency."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            entry.touch()
            self._entries.move_to_end(key)
            return entry.predictor

    def register_loader(self, key: str, loader: Callable[[], Any]) -> None:
        """Remember how to (re)build a predictor for ``key``."""
        with self._lock:
            self._loaders[key] = loader

    def put(self, key: str, predictor: Any, load_seconds: float = 0.0) -> None:
        """Insert a freshly loaded predictor, evicting LRU/idle entries as needed."""
        with self._lock:
            self._entries[key] = CacheEntry(key=key, predictor=predictor, load_seconds=load_seconds)
            self._entries.move_to_end(key)
            self._evict_locked()
        logger.info("predictor cached: %s (loaded in %.1fs, cache=%d/%d)",
                    key, load_seconds, len(self._entries), self._max_entries)

    # ---------------------------------------------------------------- eviction
    def _evict_locked(self) -> None:
        """Caller must hold the lock. Evicts idle then LRU entries above capacity."""
        now = time.monotonic()
        for key in [k for k, e in self._entries.items() if now - e.last_used > self._idle_ttl]:
            logger.info("evicting idle predictor: %s", key)
            self._entries.pop(key, None)
        while len(self._entries) > self._max_entries:
            key, entry = self._entries.popitem(last=False)
            logger.info("evicting LRU predictor: %s (uses=%d)", key, entry.uses)

    def evict_stale(self) -> int:
        """Public idle-eviction pass; returns number of entries removed."""
        with self._lock:
            before = len(self._entries)
            self._evict_locked()
            return before - len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    # ------------------------------------------------------------------- stats
    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cached_predictors": len(self._entries),
                "capacity": self._max_entries,
                "idle_ttl_seconds": self._idle_ttl,
                "entries": [
                    {"key": e.key, "uses": e.uses, "load_seconds": round(e.load_seconds, 2)}
                    for e in self._entries.values()
                ],
            }


_registry: PredictorRegistry | None = None


def get_registry() -> PredictorRegistry:
    """Process-wide registry configured from Django settings."""
    global _registry
    if _registry is None:
        engine_cfg = settings.ENGINE
        _registry = PredictorRegistry(
            max_entries=int(engine_cfg["MODEL_CACHE_SIZE"]),
            idle_ttl_seconds=int(engine_cfg["MODEL_IDLE_EVICTION_SECONDS"]),
        )
    return _registry
