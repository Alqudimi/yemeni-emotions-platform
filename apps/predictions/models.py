"""Predictions app: prediction requests, results storage and serving endpoints.

Flow: API request -> engine.predict() -> PredictionRecord rows (one per text)
-> analytics aggregation. Records keep the full per-label probabilities so
any downstream audit can recompute decisions without re-running the model.
"""

from __future__ import annotations

from django.conf import settings
from django.db import models

from apps.catalog.models import ModelVariant


class PredictionRequest(models.Model):
    """One API prediction call (batch of 1..N texts)."""

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="prediction_requests",
    )
    variant = models.ForeignKey(
        ModelVariant,
        on_delete=models.PROTECT,
        related_name="prediction_requests",
    )
    num_texts = models.PositiveSmallIntegerField(default=1)
    inference_ms = models.FloatField(default=0.0)
    cached_model = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    source = models.CharField(max_length=16, default="api", choices=[
        ("api", "API"), ("batch", "Batch"), ("demo", "Demo"),
    ])

    class Meta:
        verbose_name = "طلب تنبؤ"
        verbose_name_plural = "طلبات التنبؤ"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"#{self.pk} variant={self.variant.slug} texts={self.num_texts}"


class PredictionRecord(models.Model):
    """Per-text outcome of a request (primary + multilabel probabilities)."""

    request = models.ForeignKey(
        PredictionRequest,
        on_delete=models.CASCADE,
        related_name="records",
    )
    text = models.TextField()
    primary_emotion = models.CharField(max_length=48)
    primary_emotion_ar = models.CharField(max_length=128, blank=True)
    primary_confidence = models.FloatField()
    active_emotions = models.JSONField(default=list)
    active_emotions_ar = models.JSONField(default=list)
    primary_probabilities = models.JSONField(default=dict)
    multilabel_probabilities = models.JSONField(default=dict)

    class Meta:
        verbose_name = "نتيجة تنبؤ"
        verbose_name_plural = "نتائج التنبؤ"
        ordering = ["request", "id"]
        indexes = [models.Index(fields=["request", "primary_emotion"])]

    def __str__(self) -> str:
        return f"{self.primary_emotion} ({self.primary_confidence:.3f}) :: {self.text[:40]}"
