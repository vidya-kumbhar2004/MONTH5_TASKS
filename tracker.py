"""
src/monitoring/tracker.py
---------------------------
Thread-safe in-process metrics tracker.

Tracks per-request latency, error counts, and uptime.
The /metrics API endpoint reads from this tracker.
"""

import logging
import statistics
import threading
import time
from collections import defaultdict, deque
from typing import Dict

logger = logging.getLogger(__name__)

MAX_LATENCY_SAMPLES = 10_000   # ring buffer size


class MetricsTracker:
    """
    Collects request-level metrics: count, errors, latency.

    All operations are thread-safe via a Lock.
    """

    def __init__(self) -> None:
        self._lock        = threading.Lock()
        self._start_time  = time.time()
        self._total       = 0
        self._errors      = 0
        self._latencies   = deque(maxlen=MAX_LATENCY_SAMPLES)
        self._per_endpoint: Dict[str, int] = defaultdict(int)

    def record_request(
        self,
        endpoint: str,
        latency_ms: float,
        status_code: int,
    ) -> None:
        """Record one completed request. Thread-safe."""
        with self._lock:
            self._total += 1
            self._per_endpoint[endpoint] += 1
            self._latencies.append(latency_ms)
            if status_code >= 400:
                self._errors += 1

    def summary(self) -> dict:
        """
        Return a snapshot of all current metrics.

        Includes uptime, request totals, error rate,
        and latency percentiles (p50, p95, p99).
        """
        with self._lock:
            latencies = sorted(self._latencies)
            total     = self._total
            errors    = self._errors
            uptime    = time.time() - self._start_time
            per_ep    = dict(self._per_endpoint)

        n = len(latencies)
        if n > 0:
            avg  = statistics.mean(latencies)
            p50  = latencies[int(n * 0.50)]
            p95  = latencies[min(int(n * 0.95), n - 1)]
            p99  = latencies[min(int(n * 0.99), n - 1)]
        else:
            avg = p50 = p95 = p99 = 0.0

        error_rate = (errors / total * 100) if total > 0 else 0.0

        return {
            "uptime_seconds": round(uptime, 1),
            "total_requests": total,
            "error_count":    errors,
            "error_rate_pct": round(error_rate, 2),
            "latency_ms": {
                "avg": round(avg, 1),
                "p50": round(p50, 1),
                "p95": round(p95, 1),
                "p99": round(p99, 1),
            },
            "requests_per_endpoint": per_ep,
        }
