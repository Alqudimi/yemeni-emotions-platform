"""Engine public API: the single surface Django apps are allowed to touch.

Kept deliberately small and typed:

- :class:`ModelEngine` — high-level operations (predict, warmup, stats).
- :class:`EngineResult` — serializable outcome of one prediction call.
- :func:`get_engine` — process-wide singleton honoring Django settings.
- :func:`engine_result_to_response` — DRF-free dict shape used by serializers.

Everything below this module may import torch/transformers; nothing above it
(Django apps) does. That boundary keeps the web tier testable without ML.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from django.conf import settings

from .catalog import ModelCatalog, Taxonomy, Variant, load_catalog
from .resolution import (
    ResolvedEngine,
    VariantResolutionError,
    engine_overview,
    get_resolved_engine,
)
from .registry import get_registry

logger = logging.getLogger("yemeni.engine")

__all__ = [
    "EngineResult",
    "ModelEngine",
    "engine_result_to_response",
    "get_engine",
    "VariantResolutionError",
]


@dataclass(frozen=True)
class EngineResult:
    """One prediction call's full outcome (one text or many)."""

    variant_id: str
    family: str
    kind: str
    model_display_name: str
    labels: list[dict[str, Any]]
    items: list[dict[str, Any]] = field(default_factory=list)
    inference_ms: float = 0.0
    cached_model: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelEngine:
    """Facade orchestrating catalog resolution, caching and inference."""

    def __init__(self, catalog: ModelCatalog) -> None:
        self.catalog = catalog

    # ------------------------------------------------------------- prediction
    def predict(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        family: str | None = None,
        kind: str | None = None,
    ) -> EngineResult:
        """Analyze ``texts`` with the requested variant (or the platform default)."""
        if not texts:
            raise ValueError("texts must not be empty")
        max_batch = int(settings.ENGINE["MAX_BATCH_SIZE"])
        if len(texts) > max_batch:
            raise ValueError(f"too many texts in one request (max {max_batch})")

        resolved: ResolvedEngine = get_resolved_engine(model=model, family=family, kind=kind)
        started = time.perf_counter()
        items = resolved.predictor.predict(texts)
        inference_ms = (time.perf_counter() - started) * 1000

        logger.info(
            "predict variant=%s texts=%d cached=%s took=%.0fms",
            resolved.variant.id,
            len(texts),
            resolved.cached,
            inference_ms,
            extra={"variant": resolved.variant.id},
        )
        return EngineResult(
            variant_id=resolved.variant.id,
            family=resolved.variant.family,
            kind=resolved.variant.kind,
            model_display_name=resolved.variant.display_name,
            labels=[
                {"id": lbl.id, "name": lbl.name, "name_ar": lbl.name_ar}
                for lbl in resolved.taxonomy.labels
            ],
            items=[self._serialize_item(item) for item in items],
            inference_ms=round(inference_ms, 1),
            cached_model=resolved.cached,
        )

    @staticmethod
    def _serialize_item(item) -> dict[str, Any]:  # noqa: ANN001 — PredictionItem from predictors
        return {
            "text": item.text,
            "primary_emotion": item.primary_emotion,
            "primary_emotion_ar": item.primary_emotion_ar,
            "primary_confidence": item.primary_confidence,
            "active_emotions": item.active_emotions,
            "active_emotions_ar": item.active_emotions_ar,
            "primary_probabilities": item.primary_probabilities,
            "multilabel_probabilities": item.multilabel_probabilities,
        }

    # -------------------------------------------------------------- lifecycle
    def warmup(self, model: str | None = None, family: str | None = None,
               kind: str | None = None) -> dict[str, Any]:
        """Pre-load a variant so the first real request is fast."""
        resolved = get_resolved_engine(model=model, family=family, kind=kind)
        return {
            "variant": resolved.variant.id,
            "cached": resolved.cached,
            "engine_key": resolved.engine_key,
        }

    def evict(self) -> int:
        """Free idle predictors; returns the count of evicted entries."""
        return get_registry().evict_stale()

    def overview(self) -> dict[str, Any]:
        """Diagnostics snapshot (device, defaults, cache contents)."""
        return engine_overview()

    # ------------------------------------------------------------- inspection
    def variant_info(self, variant_id: str) -> Variant | None:
        return self.catalog.get(variant_id)

    def taxonomy_info(self, family: str) -> Taxonomy | None:
        return self.catalog.taxonomy(family)


_engine: ModelEngine | None = None


def get_engine() -> ModelEngine:
    """Process-wide engine singleton (catalog is immutable)."""
    global _engine
    if _engine is None:
        _engine = ModelEngine(load_catalog())
    return _engine


def engine_result_to_response(result: EngineResult) -> dict[str, Any]:
    """Shape used by API serializers: model metadata + items + timing."""
    return {
        "model": {
            "id": result.variant_id,
            "family": result.family,
            "kind": result.kind,
            "display_name": result.model_display_name,
        },
        "labels": result.labels,
        "results": result.items,
        "inference_ms": result.inference_ms,
        "cached_model": result.cached_model,
    }
