"""Admin for analytics rollups."""

from __future__ import annotations

from django.contrib import admin

from .models import EmotionDistribution


@admin.register(EmotionDistribution)
class EmotionDistributionAdmin(admin.ModelAdmin):
    list_display = ("date", "variant", "emotion", "count", "updated_at")
    list_filter = ("date", "variant")
    search_fields = ("emotion",)
