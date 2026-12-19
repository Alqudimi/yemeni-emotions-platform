"""Analytics app: aggregated usage & emotion distribution statistics.

All numbers are computed from stored PredictionRecord rows — no live model
calls. Aggregations run in SQL (values/annotate) so they stay fast as the
table grows; heavy historical rollups can be cached by the standard cache.
"""

from __future__ import annotations

from datetime import timedelta

from django.db import models
from django.db.models import Count
from django.utils import timezone

from apps.catalog.models import ModelVariant
from apps.predictions.models import PredictionRecord, PredictionRequest


def _round_pct(value: int, total: int) -> float:
    return round(100.0 * value / total, 2) if total else 0.0


class EmotionDistribution(models.Model):
    """Cached rollup of primary-emotion counts per (variant, day)."""

    variant = models.ForeignKey(ModelVariant, on_delete=models.CASCADE, related_name="distributions")
    date = models.DateField(db_index=True)
    emotion = models.CharField(max_length=48)
    count = models.PositiveIntegerField(default=0)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "توزيع المشاعر"
        verbose_name_plural = "توزيعات المشاعر"
        unique_together = ("variant", "date", "emotion")
        ordering = ["-date", "variant"]

    def __str__(self) -> str:
        return f"{self.date} · {self.variant.slug} · {self.emotion} = {self.count}"


def usage_summary() -> dict:
    """Platform-wide counters for the dashboard."""
    total_requests = PredictionRequest.objects.count()
    total_texts = PredictionRecord.objects.count()
    by_variant = list(
        PredictionRequest.objects.values("variant__slug", "variant__display_name")
        .annotate(requests=Count("id"), texts=Count("records"))
        .order_by("-requests")
    )
    return {
        "total_requests": total_requests,
        "total_texts": total_texts,
        "by_variant": by_variant,
    }


def emotion_breakdown(variant_slug: str | None = None, days: int = 30) -> list[dict]:
    """Primary-emotion distribution over the last N days, optionally per variant."""
    qs = PredictionRecord.objects.all()
    if variant_slug:
        qs = qs.filter(request__variant__slug=variant_slug)
    if days:
        cutoff = timezone.now() - timedelta(days=days)
        qs = qs.filter(request__created_at__gte=cutoff)
    rows = (
        qs.values("primary_emotion", "primary_emotion_ar")
        .annotate(count=Count("id"))
        .order_by("-count")
    )
    total = sum(r["count"] for r in rows)
    return [
        {
            "emotion": r["primary_emotion"],
            "emotion_ar": r["primary_emotion_ar"],
            "count": r["count"],
            "percent": _round_pct(r["count"], total),
        }
        for r in rows
    ]
