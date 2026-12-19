"""Uniform JSON error envelope for every raised exception."""

from __future__ import annotations

import logging

from django.core.exceptions import PermissionDenied
from django.http import Http404
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import exception_handler

logger = logging.getLogger("yemeni.api")

ERROR_ENVELOPE_CODES: dict[type[Exception], tuple[int, str]] = {
    Http404: (status.HTTP_404_NOT_FOUND, "not_found"),
    PermissionDenied: (status.HTTP_403_FORBIDDEN, "permission_denied"),
}


def structured_exception_handler(exc: Exception, context: dict) -> Response:
    """Wrap DRF/HTTP errors in a consistent machine-readable envelope.

    Envelope shape::

        {"error": {"code": "...", "message": "...", "details": {...}}}
    """
    response = exception_handler(exc, context)
    if response is None:
        logger.exception("Unhandled exception: %s", exc)
        return Response(
            {
                "error": {
                    "code": "server_error",
                    "message": "حدث خطأ غير متوقع في الخادم.",
                    "details": {} if response is not None else {"exception": type(exc).__name__},
                }
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    mapped_code = ERROR_ENVELOPE_CODES.get(type(exc), (exc.__class__.__name__.lower(),))
    code = getattr(exc, "default_code", None) or getattr(exc, "code", None) or mapped_code
    detail = getattr(exc, "detail", str(exc))
    if not isinstance(detail, (dict, list)):
        detail = {"message": str(detail)}

    return Response(
        {
            "error": {
                "code": code,
                "message": str(detail.get("message", detail)) if isinstance(detail, dict) else str(detail),
                "details": detail,
            }
        },
        status=response.status_code,
        headers=getattr(response, "headers", None) or None,
    )


# Friendly alias wired in REST_FRAMEWORK settings.
StructuredExceptionHandler = structured_exception_handler
