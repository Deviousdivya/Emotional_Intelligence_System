"""A small in-memory sliding-window rate limiter (standard library only)."""

from collections import deque
import threading
import time


class RateLimiter:
    def __init__(self, limit=60, window=60.0, clock=time.monotonic, max_keys=10_000):
        self.limit = limit
        self.window = window
        self.clock = clock
        self.max_keys = max_keys
        self._hits = {}
        self._lock = threading.Lock()

    def allow(self, key):
        """Record a request from `key`; return False if it is over the limit. A limit of 0 disables limiting."""
        if self.limit <= 0:
            return True
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > self.max_keys:
                self._evict(now)
            return True

    def _evict(self, now):
        for stale in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window]:
            del self._hits[stale]
