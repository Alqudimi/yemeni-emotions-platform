"""Root URL configuration.

Public surface:
- /api/v1/...   versioned REST API (all apps)
- /api/docs/    Swagger UI     /api/schema/  OpenAPI schema
- /api/redoc/   ReDoc
- /admin/       Django admin
- /healthz/     liveness probe (no auth)
"""

from __future__ import annotations

from django.contrib import admin
from django.urls import include, path
from drf_spectacular.views import (
    SpectacularAPIView,
    SpectacularRedocView,
    SpectacularSwaggerView,
)

from apps.core.views import healthz

api_v1 = [
    path("auth/", include("apps.accounts.urls_auth")),
    path("", include("apps.catalog.urls")),
    path("", include("apps.predictions.urls")),
    path("analytics/", include("apps.analytics.urls")),
]

urlpatterns = [
    path("admin/", admin.site.urls),
    path("healthz/", healthz, name="healthz"),
    path("api/v1/", include(api_v1)),
    path("api/schema/", SpectacularAPIView.as_view(), name="schema"),
    path("api/docs/", SpectacularSwaggerView.as_view(url_name="schema"), name="swagger-ui"),
    path("api/redoc/", SpectacularRedocView.as_view(url_name="schema"), name="redoc"),
]
