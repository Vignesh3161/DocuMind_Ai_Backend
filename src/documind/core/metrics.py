"""Minimal Prometheus-style metrics without an extra dependency.

Counters live in process memory. In a multi-worker deployment, scrape each
worker (or put the API behind a metrics-aware proxy); this is enough for the
latency/error dashboards in the README.
"""

import threading
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class _Bucket:
    count: int = 0
    duration_sum: float = 0.0


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, str], _Bucket] = defaultdict(_Bucket)
        self._in_flight = 0
        self._queue_depth: int | None = None

    def set_queue_depth(self, depth: int | None) -> None:
        with self._lock:
            self._queue_depth = depth

    def request_started(self) -> None:
        with self._lock:
            self._in_flight += 1

    def request_finished(
        self,
        *,
        method: str,
        route: str,
        status: int,
        duration_seconds: float,
    ) -> None:
        key = (method, route, str(status))
        with self._lock:
            current = self._requests[key]
            self._requests[key] = _Bucket(
                count=current.count + 1,
                duration_sum=current.duration_sum + duration_seconds,
            )
            self._in_flight = max(0, self._in_flight - 1)

    def render(self) -> str:
        with self._lock:
            requests = dict(self._requests)
            in_flight = self._in_flight
            queue_depth = self._queue_depth

        lines = [
            "# HELP documind_http_requests_total HTTP requests by route and status.",
            "# TYPE documind_http_requests_total counter",
        ]
        for (method, route, status), bucket in sorted(requests.items()):
            labels = f'method="{method}",route="{route}",status="{status}"'
            lines.append(f"documind_http_requests_total{{{labels}}} {bucket.count}")

        lines.extend(
            [
                "# HELP documind_http_request_duration_seconds Request duration.",
                "# TYPE documind_http_request_duration_seconds summary",
            ]
        )
        for (method, route, status), bucket in sorted(requests.items()):
            labels = f'method="{method}",route="{route}",status="{status}"'
            lines.append(
                f"documind_http_request_duration_seconds_sum{{{labels}}} "
                f"{bucket.duration_sum:.6f}"
            )
            lines.append(
                f"documind_http_request_duration_seconds_count{{{labels}}} "
                f"{bucket.count}"
            )

        lines.extend(
            [
                "# HELP documind_http_requests_in_flight Requests currently executing.",
                "# TYPE documind_http_requests_in_flight gauge",
                f"documind_http_requests_in_flight {in_flight}",
            ]
        )
        if queue_depth is not None:
            lines.extend(
                [
                    "# HELP documind_celery_queue_depth Pending jobs in the Celery queue.",
                    "# TYPE documind_celery_queue_depth gauge",
                    f"documind_celery_queue_depth {queue_depth}",
                ]
            )
        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
