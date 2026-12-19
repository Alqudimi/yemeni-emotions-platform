"""Request resolution: map a user's selection to a runnable predictor.

The public API accepts flexible selectors:
- ``model`` slug (exact variant id: "student_distilled_v3"),
- or a combination ``family`` (v2|v3) + ``kind`` (single|ensemble|distilled).

Resolution order (deterministic, documented):
1. explicit ``model`` slug wins;
2. ``family`` + ``kind`` picks the family default for that kind;
3. neither -> platform default family ensemble from settings.

Every resolved variant passes through the model store (download-once) and the
LRU registry (load-once). Thread safety: a per-key lock prevents two workers
from loading the same heavy predictor concurrently.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from django.conf import settings

from .catalog import ModelCatalog, Taxonomy, Variant, load_catalog
from .compat import ensure_backbone
from .download import get_model_store
from .predictors import (
    UnifiedPredictor,
    _resolve_device,
    load_ensemble_predictor,
    load_single_predictor,
)
from .registry import get_registry

logger = logging.getLogger("yemeni.engine")


class VariantResolutionError(LookupError):
    """Raised when the requested variant cannot be resolved or is unsupported."""


@dataclass(frozen=True)
class ResolvedEngine:
    """Everything the API layer needs after resolving a request."""

    variant: Variant
    taxonomy: Taxonomy
    predictor: UnifiedPredictor
    engine_key: str
    cached: bool


_KEY_LOCKS: dict[str, threading.Lock] = {}
_KEY_LOCKS_GUARD = threading.Lock()


def _key_lock(key: str) -> threading.Lock:
    with _KEY_LOCKS_GUARD:
        return _KEY_LOCKS.setdefault(key, threading.Lock())


def _kind_default(variant_id: str) -> str:
    """Ensemble/None -> 'ensemble'; distilled stays 'distilled'; else 'single'."""
    if variant_id.endswith("_ensemble"):
        return "ensemble"
    if variant_id.startswith("student_distilled"):
        return "distilled"
    return "single"


def resolve_variant(
    model: str | None = None,
    family: str | None = None,
    kind: str | None = None,
    catalog: ModelCatalog | None = None,
) -> Variant:
    """Resolve the explicit/implicit selectors into exactly one catalog variant."""
    cat = catalog or load_catalog()

    if model:
        variant = cat.get(model)
        if variant is None:
            raise VariantResolutionError(f"unknown model '{model}'")
        if not variant.supported:
            raise VariantResolutionError(f"model '{model}' exists but is not servable")
        return variant

    if family and kind:
        taxonomy = cat.taxonomy(family)
        if taxonomy is None:
            raise VariantResolutionError(f"unknown family '{family}' (available: v2, v3)")
        candidates = cat.find(family=family, kind=kind)
        if not candidates:
            raise VariantResolutionError(f"no {kind} models in family {family}")
        # Deterministic preference: ensemble->best accuracy, single/distilled->best macro F1
        best = max(candidates, key=lambda v: (v.quality.get("test_macro_f1") or 0.0, v.id))
        return best

    if family:
        default = cat.default_variant(family)
        if default is None:
            raise VariantResolutionError(f"family '{family}' has no default variant")
        return default

    if kind:
        default_family = settings.ENGINE["DEFAULT_VARIANT"].split("_", 1)[0]
        return resolve_variant(family=default_family, kind=kind, catalog=cat)

    default_id = settings.ENGINE["DEFAULT_VARIANT"]
    variant = cat.get(default_id)
    if variant is None:
        raise VariantResolutionError(f"configured default variant '{default_id}' not in catalog")
    return variant


def _engine_key(variant: Variant) -> str:
    device = _resolve_device(settings.ENGINE["DEVICE"])
    return f"{variant.id}::{device}"


def _build_predictor(variant: Variant, taxonomy: Taxonomy) -> UnifiedPredictor:
    """Download (once) + load a predictor for the resolved variant.

    Order matters: the backbone must be converted to local safetensors BEFORE
    the checkpoint download, because ``ensure_checkpoint`` rewrites the
    checkpoint's metrics.json backbone field to the local directory.
    """
    store = get_model_store()
    device = _resolve_device(settings.ENGINE["DEVICE"])

    # 1) Convert every needed backbone first (single/distilled: its own;
    #    ensemble: each member's) so metrics.json rewrites point at real files.
    if variant.kind in ("single", "distilled"):
        if variant.backbone:
            ensure_backbone(variant.backbone)
    else:
        for member in load_catalog().member_variants(variant.id):
            if member.backbone and member.hf_checkpoint_path:
                try:
                    ensure_backbone(member.backbone)
                except Exception as exc:  # noqa: BLE001 — members vary; log and continue
                    logger.warning("backbone conversion skipped for %s: %s", member.id, exc)

    # 2) Then fetch checkpoints (which rewrites backbone refs to local dirs).
    if variant.kind in ("single", "distilled"):
        checkpoint_dir = store.ensure_checkpoint(variant)
        return load_single_predictor(variant, taxonomy, checkpoint_dir, device)

    config_path, member_dirs = store.ensure_ensemble(variant, load_catalog())
    return load_ensemble_predictor(variant, taxonomy, config_path, member_dirs, device)


def get_resolved_engine(
    model: str | None = None,
    family: str | None = None,
    kind: str | None = None,
    *,
    force_reload: bool = False,
) -> ResolvedEngine:
    """Resolve selectors, reuse a cached live predictor when possible."""
    variant = resolve_variant(model=model, family=family, kind=kind)
    taxonomy = load_catalog().taxonomy(variant.family)
    if taxonomy is None:
        raise VariantResolutionError(f"taxonomy missing for family {variant.family}")

    engine_key = _engine_key(variant)
    registry = get_registry()

    if not force_reload:
        cached = registry.get(engine_key)
        if cached is not None:
            return ResolvedEngine(variant, taxonomy, cached, engine_key, cached=True)

    lock = _key_lock(engine_key)
    with lock:
        if not force_reload:
            cached = registry.get(engine_key)
            if cached is not None:
                return ResolvedEngine(variant, taxonomy, cached, engine_key, cached=True)

        started = time.perf_counter()
        predictor = _build_predictor(variant, taxonomy)
        elapsed = time.perf_counter() - started
        registry.put(engine_key, predictor, load_seconds=elapsed)
        return ResolvedEngine(variant, taxonomy, predictor, engine_key, cached=False)


def engine_overview() -> dict[str, Any]:
    """Snapshot for diagnostics: catalog size, cache state, device, defaults."""
    cat = load_catalog()
    device = _resolve_device(settings.ENGINE["DEVICE"])
    return {
        "device": device,
        "default_variant": settings.ENGINE["DEFAULT_VARIANT"],
        "variants_total": len(cat.variants),
        "families": {fam: tax.num_labels for fam, tax in cat.taxonomies.items()},
        "cache": get_registry().stats(),
    }
