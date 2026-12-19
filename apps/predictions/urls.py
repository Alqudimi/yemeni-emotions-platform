"""Predictions URLs (mounted at /api/v1/)."""

from __future__ import annotations

from django.urls import path

from .views import MyHistoryView, PredictView, WarmupView

app_name = "predictions"

urlpatterns = [
    path("predict/", PredictView.as_view(), name="predict"),
    path("predict/warmup/", WarmupView.as_view(), name="predict-warmup"),
    path("predict/history/", MyHistoryView.as_view(), name="predict-history"),
]
