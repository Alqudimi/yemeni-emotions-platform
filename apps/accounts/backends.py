"""API-key authentication backend (checked after JWT fails)."""

from __future__ import annotations

from django.contrib.auth.backends import ModelBackend

from .models import APIKey


class APIKeyBackend(ModelBackend):
    """Authenticate requests carrying a valid X-API-Key header."""

    def authenticate(self, request=None, username=None, password=None, **kwargs):
        raw_key = request.headers.get("X-API-Key") if request is not None else None
        if not raw_key:
            return None
        record = APIKey.authenticate_raw(raw_key)
        if record is None:
            return None
        return record.user

    def authenticate_header(self, request):  # pragma: no cover — DRF integration detail
        return "X-API-Key"
