"""Accounts URLs (wired as /api/v1/auth/)."""

from __future__ import annotations

from django.urls import include, path
from rest_framework.routers import DefaultRouter
from rest_framework_simplejwt.views import TokenRefreshView

from .views import APIKeyViewSet, LoginView, MeView, RegisterView

router = DefaultRouter()
router.register(r"api-keys", APIKeyViewSet, basename="api-keys")

urlpatterns = [
    path("register/", RegisterView.as_view(), name="register"),
    path("login/", LoginView.as_view(), name="login"),
    path("refresh/", TokenRefreshView.as_view(), name="token_refresh"),
    path("me/", MeView.as_view(), name="me"),
    path("", include(router.urls)),
]
