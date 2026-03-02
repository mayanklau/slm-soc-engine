"""Shared utilities for Agentic SOC."""

from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


def generate_event_id() -> str:
    """Generate a unique event ID."""
    return str(uuid.uuid4())


def timestamp_now() -> str:
    """Return current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def compute_hash(data: str) -> str:
    """Compute SHA-256 hash of data string."""
    return hashlib.sha256(data.encode()).hexdigest()


def chunk_list(lst: list, size: int) -> list[list]:
    """Split a list into chunks of given size."""
    return [lst[i : i + size] for i in range(0, len(lst), size)]


class RateLimiter:
    """Token-bucket rate limiter for EPS control."""

    def __init__(self, max_rate: int, window_seconds: float = 1.0):
        self.max_rate = max_rate
        self.window = window_seconds
        self.tokens = max_rate
        self.last_refill = time.monotonic()

    def acquire(self) -> bool:
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.max_rate, self.tokens + elapsed * self.max_rate)
        self.last_refill = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


class MetricsCollector:
    """Simple metrics collection for system monitoring."""

    def __init__(self):
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = {}

    def increment(self, name: str, value: int = 1):
        self._counters[name] = self._counters.get(name, 0) + value

    def gauge(self, name: str, value: float):
        self._gauges[name] = value

    def observe(self, name: str, value: float):
        if name not in self._histograms:
            self._histograms[name] = []
        self._histograms[name].append(value)

    def get_stats(self) -> dict[str, Any]:
        return {
            "counters": dict(self._counters),
            "gauges": dict(self._gauges),
            "histograms": {
                k: {
                    "count": len(v),
                    "mean": sum(v) / len(v) if v else 0,
                    "max": max(v) if v else 0,
                    "min": min(v) if v else 0,
                }
                for k, v in self._histograms.items()
            },
        }


# Global metrics instance
metrics = MetricsCollector()
