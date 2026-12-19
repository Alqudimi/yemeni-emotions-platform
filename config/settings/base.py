"""Base settings shared by every environment (dev / prod / test).

Design rules:
- Every tunable reads from environment variables with a safe default (12-factor).
- ML-engine concerns (model store paths, device, warm-up) live here and are
  consumed only by the ``engine`` package; apps never touch ML code directly.
- Clean-code: names are explicit, groups are ordered, no magic values inline.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
import os

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

VENDOR_DIR = BASE_DIR / "vendor"
# Upstream inference packages are vendored read-only and imported through sys.path.
sys.path.insert(0, str(VENDOR_DIR / "yemeni_emotion_analysis_pro" / "src"))
sys.path.insert(0, str(VENDOR_DIR / "yemeni_emotion_analysis_pro_v3" / "src"))

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "django-insecure-change-me-in-production")
DEBUG = os.getenv("DJANGO_DEBUG", "true").lower() == "true"
ALLOWED_HOSTS = [h.strip() for h in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]

CSRF_TRUSTED_ORIGINS = [
    o.strip() for o in os.getenv("DJANGO_CSRF_TRUSTED_ORIGINS", "").split(",") if o.strip()
]

# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------
DJANGO_APPS: list[str] = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
]

THIRD_PARTY_APPS: list[str] = [
    "rest_framework",
    "rest_framework_simplejwt",
    "drf_spectacular",
    "django_filters",
    "corsheaders",
]

LOCAL_APPS: list[str] = [
    "apps.core",
    "apps.accounts",
    "apps.catalog",
    "apps.predictions",
    "apps.analytics",
]

INSTALLED_APPS = DJANGO_APPS + THIRD_PARTY_APPS + LOCAL_APPS

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
MIDDLEWARE: list[str] = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "apps.core.middleware.RequestTimingMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

TEMPLATES: list[dict] = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
DATABASES: dict = {
    "default": {
        "ENGINE": os.getenv("DB_ENGINE", "django.db.backends.sqlite3"),
        "NAME": os.getenv("DB_NAME", str(BASE_DIR / "var" / "db.sqlite3")),
        "USER": os.getenv("DB_USER", ""),
        "PASSWORD": os.getenv("DB_PASSWORD", ""),
        "HOST": os.getenv("DB_HOST", ""),
        "PORT": os.getenv("DB_PORT", ""),
        "CONN_MAX_AGE": int(os.getenv("DB_CONN_MAX_AGE", "60")),
    }
}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ---------------------------------------------------------------------------
# Redis / Celery (optional; gracefully degrade in dev)
# ---------------------------------------------------------------------------
REDIS_URL = os.getenv("REDIS_URL", "")
if REDIS_URL:
    CACHES: dict = {
        "default": {
            "BACKEND": "django_redis.cache.RedisCache",
            "LOCATION": REDIS_URL,
            "OPTIONS": {"CLIENT_CLASS": "django_redis.client.DefaultClient"},
        }
    }
    CELERY_BROKER_URL = REDIS_URL
    CELERY_RESULT_BACKEND = REDIS_URL
else:
    CACHES = {
        "default": {
            "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
            "LOCATION": "yemeni-emotions-cache",
        }
    }
CELERY_TASK_ALWAYS_EAGER = os.getenv("CELERY_TASK_ALWAYS_EAGER", "true").lower() == "true"

# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
AUTH_USER_MODEL = "accounts.User"

AUTHENTICATION_BACKENDS = [
    "apps.accounts.backends.APIKeyBackend",
    "django.contrib.auth.backends.ModelBackend",
]

REST_FRAMEWORK: dict = {
    "DEFAULT_AUTHENTICATION_CLASSES": (
        "apps.accounts.authentication.APITokenAuthentication",
        "rest_framework.authentication.SessionAuthentication",
    ),
    "DEFAULT_PERMISSION_CLASSES": ("rest_framework.permissions.IsAuthenticated",),
    "DEFAULT_FILTER_BACKENDS": ("django_filters.rest_framework.DjangoFilterBackend",),
    "DEFAULT_PAGINATION_CLASS": "apps.core.pagination.StandardPagination",
    "PAGE_SIZE": 20,
    "DEFAULT_THROTTLE_CLASSES": (
        "rest_framework.throttling.UserRateThrottle",
        "rest_framework.throttling.AnonRateThrottle",
    ),
    "DEFAULT_THROTTLE_RATES": {
        "user": os.getenv("THROTTLE_USER", "120/hour"),
        "anon": os.getenv("THROTTLE_ANON", "30/hour"),
        "predict": os.getenv("THROTTLE_PREDICT", "60/min"),
        "burst": os.getenv("THROTTLE_BURST", "30/min"),
    },
    "DEFAULT_SCHEMA_CLASS": "drf_spectacular.openapi.AutoSchema",
    "EXCEPTION_HANDLER": "apps.core.exceptions.StructuredExceptionHandler",
}

SPECTACULAR_SETTINGS: dict = {
    "TITLE": "Yemeni Emotions Platform API",
    "DESCRIPTION": (
        "منصة تحليل المشاعر للعربية اليمنية — REST API كاملة على نماذج "
        "eng7mi/yemeni-emotion-analysis-pro (6 فئات v3، 13 فئة v2، فردي/ensemble/مقطر)."
    ),
    "VERSION": "1.0.0",
    "SERVE_INCLUDE_SCHEMA": False,
    "COMPONENT_SPLIT_REQUEST": True,
    "SWAGGER_UI_SETTINGS": {"persistAuthorization": True},
}

from datetime import timedelta  # noqa: E402  (kept next to JWT block on purpose)

SIMPLE_JWT: dict = {
    "ACCESS_TOKEN_LIFETIME": timedelta(minutes=int(os.getenv("JWT_ACCESS_MINUTES", "60"))),
    "REFRESH_TOKEN_LIFETIME": timedelta(days=int(os.getenv("JWT_REFRESH_DAYS", "7"))),
    "ROTATE_REFRESH_TOKENS": True,
    "BLACKLIST_AFTER_ROTATION": False,
    "AUTH_HEADER_TYPES": ("Bearer",),
}

# ---------------------------------------------------------------------------
# CORS (frontend will be built later; keep configurable)
# ---------------------------------------------------------------------------
CORS_ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()
]
CORS_ALLOW_CREDENTIALS = True

# ---------------------------------------------------------------------------
# i18n / timezone
# ---------------------------------------------------------------------------
LANGUAGE_CODE = "ar"
TIME_ZONE = os.getenv("TIME_ZONE", "Asia/Aden")
USE_I18N = True
USE_TZ = True

# ---------------------------------------------------------------------------
# Static files (admin + swagger UI)
# ---------------------------------------------------------------------------
STATIC_URL = "static/"
STATIC_ROOT = Path(os.getenv("STATIC_ROOT", str(BASE_DIR / "var" / "static")))
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage"},
}

# ---------------------------------------------------------------------------
# Logging (structured, production-friendly)
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOGGING: dict = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "verbose": {
            "format": "[{asctime}] {levelname} {name} :: {message}",
            "style": "{",
        },
        "json": {
            "()": "apps.core.logging.JSONFormatter",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": os.getenv("LOG_FORMATTER", "verbose"),
        },
    },
    "root": {"handlers": ["console"], "level": "INFO"},
    "loggers": {
        "django.request": {"handlers": ["console"], "level": "WARNING", "propagate": False},
        "yemeni.engine": {"handlers": ["console"], "level": LOG_LEVEL, "propagate": False},
        "yemeni.api": {"handlers": ["console"], "level": LOG_LEVEL, "propagate": False},
    },
}

# ---------------------------------------------------------------------------
# ML Engine configuration (consumed ONLY by the engine package)
# ---------------------------------------------------------------------------
ENGINE: dict = {
    # Where checkpoint + backbone artifacts are stored on disk.
    "MODELS_ROOT": Path(os.getenv("MODELS_ROOT", str(BASE_DIR / "var" / "models"))),
    # HF repo id of the model suite (read-only usage).
    "HF_REPO_ID": os.getenv("HF_REPO_ID", "eng7mi/yemeni-emotion-analysis-pro"),
    "HF_TOKEN": os.getenv("HF_TOKEN", ""),
    # Device: auto|cpu|cuda.
    "DEVICE": os.getenv("ENGINE_DEVICE", "auto"),
    # Snapshot the model catalog into the DB on migrate/seed.
    "CATALOG_SEED": os.getenv("ENGINE_CATALOG_SEED", str(BASE_DIR / "engine" / "catalog" / "catalog.json")),
    # Maximum texts per prediction request (protects memory/CPU).
    "MAX_BATCH_SIZE": int(os.getenv("ENGINE_MAX_BATCH", "128")),
    # Maximum characters per input text (matches training max_length≈192 tokens).
    "MAX_TEXT_CHARS": int(os.getenv("ENGINE_MAX_TEXT_CHARS", "2000")),
    # Idle seconds before a loaded model is evicted from RAM (LRU eviction).
    "MODEL_IDLE_EVICTION_SECONDS": int(os.getenv("ENGINE_MODEL_IDLE_EVICTION_SECONDS", "900")),
    # Number of in-memory predictor instances kept loaded (LRU).
    "MODEL_CACHE_SIZE": int(os.getenv("ENGINE_MODEL_CACHE_SIZE", "4")),
    # Allow Anonymous predictions on the public predict endpoint (dev convenience).
    "ALLOW_ANON_PREDICT": os.getenv("ENGINE_ALLOW_ANON_PREDICT", "true").lower() == "true",
    # Default composite used when the caller does not pick a model explicitly.
    "DEFAULT_VARIANT": os.getenv("ENGINE_DEFAULT_VARIANT", "v3_ensemble"),
}
