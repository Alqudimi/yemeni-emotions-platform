"""DRF authentication combining JWT and API keys with a clean precedence."""

from __future__ import annotations

from rest_framework import authentication, exceptions

from .models import APIKey


class APITokenAuthentication(authentication.BaseAuthentication):
    """Try JWT first, then fall back to the X-API-Key header."""

    def __init__(self) -> None:
        super().__init__()
        from rest_framework_simplejwt.authentication import JWTAuthentication

        self._jwt = JWTAuthentication()

    def authenticate(self, request):
        jwt_result = None
        try:
            jwt_result = self._jwt.authenticate(request)
        except exceptions.AuthenticationFailed:
            jwt_result = None
        if jwt_result is not None:
            return jwt_result

        raw_key = request.headers.get("X-API-Key")
        if not raw_key:
            return None  # anonymous; permission classes decide
        record = APIKey.authenticate_raw(raw_key)
        if record is None:
            raise exceptions.AuthenticationFailed("مفتاح API غير صالح أو منتهي.")
        return (record.user, record)
