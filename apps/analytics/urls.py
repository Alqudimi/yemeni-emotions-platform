"""Analytics URLs (mounted at /api/v1/analytics/)."""

from __future__ import annotations

from django.urls import path

from .views import EmotionBreakdownView, UsageSummaryView

app_name = "analytics"

urlpatterns = [
    path("summary/", UsageSummaryView.as_view(), name="usage-summary"),
    path("emotions/", EmotionBreakdownView.as_view(), name="emotion-breakdown"),
]
