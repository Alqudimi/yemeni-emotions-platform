"""Catalog URLs (mounted at /api/v1/)."""

from __future__ import annotations

from django.urls import path

from .views import (
    EngineOverviewView,
    FamilyListView,
    VariantDetailView,
    VariantListView,
)

app_name = "catalog"

urlpatterns = [
    path("models/families/", FamilyListView.as_view(), name="families"),
    path("models/", VariantListView.as_view(), name="variants"),
    path("models/<slug:slug>/", VariantDetailView.as_view(), name="variant-detail"),
    path("engine/overview/", EngineOverviewView.as_view(), name="engine-overview"),
]
