"""Request-timing middleware: logs method, path, status and duration for every API call."""

from __future__ import annotations

import time

import logging

logger = logging.getLogger("yemeni.api")


class RequestTimingMiddleware:
    """Log each request in one structured line (path, status, duration in ms)."""

    def __init__(self, get_response) -> None:
        self.get_response = get_response

    def __call__(self, request):
        started = time.perf_counter()
        response = self.get_response(request)
        duration_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "%s %s -> %s",
            request.method,
            request.path,
            response.status_code,
            extra={
                "status_code": response.status_code,
                "path": request.path,
                "method": request.method,
                "duration_ms": round(duration_ms, 1),
            },
        )
        response["X-Request-Duration-ms"] = f"{duration_ms:.1f}"
        return response
