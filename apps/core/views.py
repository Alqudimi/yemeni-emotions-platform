"""Health probe: liveness for load balancers and container orchestrators."""

from __future__ import annotations

from django.db import connection
from django.http import JsonResponse


def healthz(request):
    """Return 200 when the process is alive; include DB reachability as data."""
    db_ok = True
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
    except Exception:  # noqa: BLE001 — the probe must never raise
        db_ok = False
    return JsonResponse(
        {"status": "ok", "database": "up" if db_ok else "down", "service": "yemeni-emotions-platform"},
        status=200 if db_ok else 503,
    )
