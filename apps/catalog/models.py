"""Catalog app: DB mirror of the engine's static catalog.

The engine's catalog.json is the source of truth; these models are seeded
from it (management command ``seed_models``) so the API can filter, search
and join predictions efficiently. A ``catalog_revision`` per row enables
incremental re-syncing without touching predictions history.
"""

from __future__ import annotations

from django.db import models


class ModelFamily(models.Model):
    """A model family: v2 (13 emotions) or v3 (6 emotions)."""

    name = models.SlugField(unique=True)  # v2 | v3
    version = models.CharField(max_length=32)  # 13-emotions | 6-emotions
    num_labels = models.PositiveSmallIntegerField()
    multi_label = models.BooleanField(default=True)

    class Meta:
        verbose_name = "عائلة النماذج"
        verbose_name_plural = "عائلات النماذج"
        ordering = ["name"]

    def __str__(self) -> str:
        return f"{self.name} ({self.version})"


class Label(models.Model):
    """A taxonomy entry belonging to a family."""

    family = models.ForeignKey(ModelFamily, on_delete=models.CASCADE, related_name="labels")
    index = models.PositiveSmallIntegerField()
    name = models.CharField(max_length=48)
    name_ar = models.CharField(max_length=128)

    class Meta:
        verbose_name = "وسم الشعور"
        verbose_name_plural = "وسوم المشاعر"
        ordering = ["family", "index"]
        unique_together = [("family", "index"), ("family", "name")]

    def __str__(self) -> str:
        return f"{self.name} — {self.name_ar}"


class ModelVariant(models.Model):
    """One selectable model variant (single / ensemble / distilled)."""

    class Kind(models.TextChoices):
        SINGLE = "single", "نموذج فردي"
        ENSEMBLE = "ensemble", "خليط"
        DISTILLED = "distilled", "مقطر"

    slug = models.SlugField(unique=True)
    family = models.ForeignKey(ModelFamily, on_delete=models.PROTECT, related_name="variants")
    kind = models.CharField(max_length=16, choices=Kind.choices)
    display_name = models.CharField(max_length=128)
    description = models.TextField(blank=True)
    backbone = models.CharField(max_length=128, blank=True)
    members = models.JSONField(default=list, blank=True, help_text="أعضاء الخليط (لـ ensemble)")
    params_millions = models.FloatField(null=True, blank=True)
    is_transformer = models.BooleanField(default=True)
    supported = models.BooleanField(default=True)
    # quality metrics (test split, as reported upstream)
    test_accuracy = models.FloatField(null=True, blank=True)
    test_macro_f1 = models.FloatField(null=True, blank=True)
    test_weighted_f1 = models.FloatField(null=True, blank=True)
    test_ece = models.FloatField(null=True, blank=True)
    test_top2_accuracy = models.FloatField(null=True, blank=True)
    winner_strategy = models.CharField(max_length=64, blank=True)
    # upstream identifiers
    hf_checkpoint_path = models.CharField(max_length=255, blank=True)
    hf_ensemble_config = models.CharField(max_length=255, blank=True)
    catalog_revision = models.CharField(max_length=64, default="seed-1")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "نموذج"
        verbose_name_plural = "النماذج"
        ordering = ["family__name", "kind", "-test_macro_f1"]
        indexes = [
            models.Index(fields=["family", "kind"]),
        ]

    def __str__(self) -> str:
        return f"{self.display_name} [{self.kind}]"

    @property
    def quality_summary(self) -> dict:
        return {
            "test_accuracy": self.test_accuracy,
            "test_macro_f1": self.test_macro_f1,
            "test_ece": self.test_ece,
            "winner_strategy": self.winner_strategy or None,
        }
