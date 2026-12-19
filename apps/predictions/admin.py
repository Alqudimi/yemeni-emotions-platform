"""Admin for predictions: read-centric with request-level drill-down."""

from __future__ import annotations

from django.contrib import admin

from .models import PredictionRecord, PredictionRequest


class PredictionRecordInline(admin.TabularInline):
    model = PredictionRecord
    extra = 0
    readonly_fields = (
        "text", "primary_emotion", "primary_emotion_ar", "primary_confidence",
        "active_emotions", "primary_probabilities", "multilabel_probabilities",
    )
    can_delete = False


@admin.register(PredictionRequest)
class PredictionRequestAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "variant", "num_texts", "inference_ms", "cached_model", "created_at", "source")
    list_filter = ("variant", "source", "cached_model", "created_at")
    search_fields = ("user__username", "variant__slug")
    date_hierarchy = "created_at"
    inlines = [PredictionRecordInline]
    readonly_fields = ("user", "variant", "num_texts", "inference_ms", "cached_model", "created_at", "source")


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = ("request", "primary_emotion", "primary_confidence", "text_preview")
    list_filter = ("primary_emotion",)
    search_fields = ("text", "primary_emotion")

    @admin.display(description="النص")
    def text_preview(self, obj: PredictionRecord) -> str:
        return obj.text[:60]
