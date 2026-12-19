"""Test settings: in-memory sqlite, fast hashing, deterministic engine."""

from __future__ import annotations

from .base import *  # noqa: F401,F403

DEBUG = False
DATABASES["default"] = {  # noqa: F405
    "ENGINE": "django.db.backends.sqlite3",
    "NAME": ":memory:",
    "TEST": {"NAME": ":memory:"},
}
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
EMAIL_BACKEND = "django.core.mail.backends.locmem.EmailBackend"
CACHES = {
    "default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "test-cache"},
}
REST_FRAMEWORK["DEFAULT_THROTTLE_RATES"] = {  # noqa: F405
    "user": "1000/day",
    "anon": "1000/day",
    "predict": "1000/min",
    "burst": "1000/min",
}
