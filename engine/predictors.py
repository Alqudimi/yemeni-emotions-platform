"""Unified predictor wrappers around the vendored upstream packages.

Two upstream predictor classes exist:

- ``yemeni_emotion_analysis_pro.inference.YemeniEmotionPredictor`` (v2, 13 labels)
- ``yemeni_emotion_analysis_pro.v3.inference.YemeniEmotionV3Predictor`` (v3, 6 labels)

Both are wrapped behind one interface (:class:`UnifiedPredictor`) so the rest of
the platform is family-agnostic. Postprocessing values calibrated upstream
(temperature, logit-adjust tau, thresholds...) are read from each checkpoint's
metrics.json and applied exactly like the reference pipeline.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import Taxonomy, Variant

logger = logging.getLogger("yemeni.engine")


class PredictorError(RuntimeError):
    """Raised when loading or running a predictor fails."""


@dataclass(frozen=True)
class PredictionItem:
    """Normalized per-text prediction shared by both families."""

    text: str
    primary_emotion: str
    primary_emotion_ar: str
    primary_confidence: float
    active_emotions: list[str]
    active_emotions_ar: list[str]
    primary_probabilities: dict[str, float]
    multilabel_probabilities: dict[str, float]


class UnifiedPredictor:
    """Thin unified facade over the v2/v3 upstream predictors."""

    def __init__(self, variant: Variant, taxonomy: Taxonomy, predictor: Any, family: str) -> None:
        self.variant = variant
        self.taxonomy = taxonomy
        self._predictor = predictor
        self.family = family

    @property
    def label_names(self) -> tuple[str, ...]:
        return self.taxonomy.label_names

    def predict(self, texts: list[str], batch_size: int = 32) -> list[PredictionItem]:
        """Run inference and normalize the upstream dict into PredictionItem."""
        if not texts:
            return []
        raw_results = self._predictor.predict(texts, batch_size=batch_size)
        items: list[PredictionItem] = []
        for raw in raw_results:
            items.append(
                PredictionItem(
                    text=raw.get("text", ""),
                    primary_emotion=raw.get("primary_emotion", ""),
                    primary_emotion_ar=raw.get("primary_emotion_ar", ""),
                    primary_confidence=float(raw.get("primary_confidence", 0.0)),
                    active_emotions=list(raw.get("active_emotions", [])),
                    active_emotions_ar=list(raw.get("active_emotions_ar", [])),
                    primary_probabilities=dict(raw.get("primary_probabilities", {})),
                    multilabel_probabilities=dict(raw.get("multilabel_probabilities", {})),
                )
            )
        return items


# ---------------------------------------------------------------------------
# Construction helpers (v2 / v3)
# ---------------------------------------------------------------------------


def _resolve_device(requested: str) -> str:
    """Translate the configured device ('auto'|'cpu'|'cuda') into a concrete one."""
    if requested == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001 — torch always present, defensive only
            return "cpu"
    return requested


def _apply_single_postproc(predictor: Any, metrics_path: Path) -> None:
    """Load upstream-calibrated postprocessing from metrics.json onto the predictor."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    postproc = metrics.get("postprocessing", {})
    if not postproc:
        return
    predictor.global_temperature = float(postproc.get("temperature", 1.0))
    predictor.logit_adjust_tau = float(postproc.get("logit_adjust_tau", 0.0))
    predictor.fusion_alpha = float(postproc.get("fusion_alpha", 0.15))
    if postproc.get("class_log_priors") is not None:
        predictor.class_log_priors = np.asarray(postproc["class_log_priors"], dtype=np.float64)
    if postproc.get("class_bias") is not None:
        predictor.class_bias = np.asarray(postproc["class_bias"], dtype=np.float64)
    if postproc.get("fine_fusion_alpha") is not None:
        predictor.fine_fusion_alpha = float(postproc["fine_fusion_alpha"])
    thresholds = postproc.get("thresholds")
    if thresholds is not None:
        predictor.thresholds = np.asarray(thresholds, dtype=np.float32)


def load_single_predictor(
    variant: Variant,
    taxonomy: Taxonomy,
    checkpoint_dir: Path,
    device: str,
) -> UnifiedPredictor:
    """Load one single/distilled checkpoint as a unified predictor."""
    try:
        if variant.family == "v2":
            from yemeni_emotion_analysis_pro.inference import YemeniEmotionPredictor as PredictorCls
            predictor = PredictorCls(model_dirs=[checkpoint_dir], device=device, lazy_load=False)
            _apply_single_postproc(predictor, checkpoint_dir / "metrics.json")
            return UnifiedPredictor(variant, taxonomy, predictor, family="v2")
        if variant.family == "v3":
            from yemeni_emotion_analysis_pro.v3.inference import YemeniEmotionV3Predictor as PredictorCls
            predictor = PredictorCls(model_dirs=[checkpoint_dir], device=device, lazy_load=False)
            _apply_single_postproc(predictor, checkpoint_dir / "metrics.json")
            return UnifiedPredictor(variant, taxonomy, predictor, family="v3")
        raise PredictorError(f"unsupported family: {variant.family}")
    except PredictorError:
        raise
    except Exception as exc:  # noqa: BLE001 — one clear error for any loading failure
        raise PredictorError(f"failed to load {variant.id}: {exc}") from exc


def load_ensemble_predictor(
    variant: Variant,
    taxonomy: Taxonomy,
    config_path: Path,
    member_dirs: list[Path],
    device: str,
) -> UnifiedPredictor:
    """Load a calibrated ensemble (config + member checkpoints) as one predictor."""
    try:
        if variant.family == "v2":
            from yemeni_emotion_analysis_pro.inference import YemeniEmotionPredictor as PredictorCls

            predictor = PredictorCls.from_ensemble_config(config_path, models_root=member_dirs[0].parent)
            predictor.device = __import__("torch").device(device)
            return UnifiedPredictor(variant, taxonomy, predictor, family="v2")
        if variant.family == "v3":
            from yemeni_emotion_analysis_pro.v3.inference import YemeniEmotionV3Predictor as PredictorCls

            predictor = PredictorCls.from_ensemble_config(config_path, models_root=member_dirs[0].parent)
            predictor.device = __import__("torch").device(device)
            return UnifiedPredictor(variant, taxonomy, predictor, family="v3")
        raise PredictorError(f"unsupported family: {variant.family}")
    except PredictorError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PredictorError(f"failed to load ensemble {variant.id}: {exc}") from exc
