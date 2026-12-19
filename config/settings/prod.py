"""Production settings: hardened defaults, no debug, real secret required."""

from __future__ import annotations

import os

from .base import *  # noqa: F401,F403
from .base import SECRET_KEY  # noqa: F401

DEBUG = False

# Fail fast if the operator forgot to set a real secret in production.
if os.getenv("DJANGO_SECRET_KEY", "").startswith("django-insecure"):
    raise RuntimeError("DJANGO_SECRET_KEY must be set to a strong value in production.")

SECURE_SSL_REDIRECT = os.getenv("SECURE_SSL_REDIRECT", "true").lower() == "true"
SECURE_HSTS_SECONDS = int(os.getenv("SECURE_HSTS_SECONDS", "31536000"))
SECURE_HSTS_INCLUDE_SUBDOMAINS = True
SECURE_HSTS_PRELOAD = True
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SESSION_COOKIE_SECURE = True
CSRF_COOKIE_SECURE = True
SECURE_REFERRER_POLICY = "same-origin"
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = "DENY"
