"""Core app: cross-cutting concerns shared by every other app.

Contains no models of its own (abstract only) — pagination, exception handling,
structured logging, request timing middleware and the healthz view.
"""

from __future__ import annotations
