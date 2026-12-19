"""Comprehensive, honest evaluation suite for Single-Label + Multi-Label Yemeni Emotion Analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    hamming_loss,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .config import LABEL_COLS, NEUTRAL_IDX, NUM_LABELS


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) for multi-class probabilities."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            ece += abs(accuracies[mask].mean() - confidences[mask].mean()) * mask.mean()
    return float(ece)


def decode_multilabel_with_constraints(
    primary_probs: np.ndarray,
    multi_probs: np.ndarray,
    thresholds: np.ndarray,
    enforce_primary_in_multi: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized decoding respecting the dataset's exact taxonomy rules:
    1. Every row has at least 1 label and at most 2 labels.
    2. NEUTRAL is strictly mutually exclusive with all 12 emotions.
    3. If `enforce_primary_in_multi=True`, the predicted primary class is always active.
    """
    n = primary_probs.shape[0]
    primary_pred = primary_probs.argmax(axis=1)
    multi_pred = np.zeros((n, NUM_LABELS), dtype=np.int8)

    is_neutral = primary_pred == NEUTRAL_IDX
    multi_pred[is_neutral, NEUTRAL_IDX] = 1

    non_idx = np.where(~is_neutral)[0]
    if len(non_idx) > 0:
        p_cls = primary_pred[non_idx]
        margins = multi_probs[non_idx] - thresholds[None, :]
        margins[:, NEUTRAL_IDX] = -1e9

        if enforce_primary_in_multi:
            multi_pred[non_idx, p_cls] = 1
            margins[np.arange(len(non_idx)), p_cls] = -1e9
            best_sec = margins.argmax(axis=1)
            best_val = margins[np.arange(len(non_idx)), best_sec]
            has_sec = best_val >= 0.0
            if np.any(has_sec):
                multi_pred[non_idx[has_sec], best_sec[has_sec]] = 1
        else:
            top2 = np.argsort(-margins, axis=1)[:, :2]
            top2_vals = np.take_along_axis(margins, top2, axis=1)
            for k in range(2):
                ok = top2_vals[:, k] >= 0.0
                if np.any(ok):
                    multi_pred[non_idx[ok], top2[ok, k]] = 1
            none_active = multi_pred[non_idx].sum(axis=1) == 0
            if np.any(none_active):
                multi_pred[non_idx[none_active], p_cls[none_active]] = 1

    return primary_pred, multi_pred


def evaluate_predictions(
    y_primary_true: np.ndarray,
    y_multi_true: np.ndarray,
    primary_probs: np.ndarray,
    multi_probs: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute complete single-label, multi-label, probability, and per-class metrics."""
    if thresholds is None:
        thresholds = np.full(NUM_LABELS, 0.5, dtype=np.float32)

    y_primary_pred, y_multi_pred = decode_multilabel_with_constraints(
        primary_probs, multi_probs, thresholds, enforce_primary_in_multi=True
    )

    # Single-label metrics
    prim_acc = float(accuracy_score(y_primary_true, y_primary_pred))
    prim_bal_acc = float(balanced_accuracy_score(y_primary_true, y_primary_pred))
    prim_macro_f1 = float(f1_score(y_primary_true, y_primary_pred, average="macro", zero_division=0))
    prim_weighted_f1 = float(f1_score(y_primary_true, y_primary_pred, average="weighted", zero_division=0))

    # Top-2 & Top-3 primary accuracy
    top2 = np.argsort(-primary_probs, axis=1)[:, :2]
    top3 = np.argsort(-primary_probs, axis=1)[:, :3]
    top2_acc = float(np.mean([y_primary_true[i] in top2[i] for i in range(len(y_primary_true))]))
    top3_acc = float(np.mean([y_primary_true[i] in top3[i] for i in range(len(y_primary_true))]))

    # Multi-label metrics
    y_multi_true_int = y_multi_true.astype(np.int8)
    ml_element_acc = float(1.0 - hamming_loss(y_multi_true_int, y_multi_pred))
    ml_subset_acc = float(accuracy_score(y_multi_true_int, y_multi_pred))
    ml_micro_f1 = float(f1_score(y_multi_true_int, y_multi_pred, average="micro", zero_division=0))
    ml_macro_f1 = float(f1_score(y_multi_true_int, y_multi_pred, average="macro", zero_division=0))
    ml_weighted_f1 = float(f1_score(y_multi_true_int, y_multi_pred, average="weighted", zero_division=0))
    ml_samples_f1 = float(f1_score(y_multi_true_int, y_multi_pred, average="samples", zero_division=0))

    # Ranking / probability quality
    try:
        ml_map = float(average_precision_score(y_multi_true_int, multi_probs, average="macro"))
        ml_roc_auc = float(roc_auc_score(y_multi_true_int, multi_probs, average="macro"))
    except ValueError:
        ml_map, ml_roc_auc = 0.0, 0.0

    eps = 1e-7
    clipped_prim = np.clip(primary_probs, eps, 1.0 - eps)
    clipped_prim = clipped_prim / clipped_prim.sum(axis=1, keepdims=True)
    prim_logloss = float(log_loss(y_primary_true, clipped_prim, labels=list(range(NUM_LABELS))))
    prim_ece = compute_ece(clipped_prim, y_primary_true)

    # Per-class breakdowns
    p_prec, p_rec, p_f1, p_sup = precision_recall_fscore_support(
        y_primary_true, y_primary_pred, labels=list(range(NUM_LABELS)), zero_division=0
    )
    m_prec, m_rec, m_f1, m_sup = precision_recall_fscore_support(
        y_multi_true_int, y_multi_pred, average=None, zero_division=0
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for i, label in enumerate(LABEL_COLS):
        per_class[label] = {
            "primary_precision": round(float(p_prec[i]), 4),
            "primary_recall": round(float(p_rec[i]), 4),
            "primary_f1": round(float(p_f1[i]), 4),
            "primary_support": int(p_sup[i]),
            "multilabel_precision": round(float(m_prec[i]), 4),
            "multilabel_recall": round(float(m_rec[i]), 4),
            "multilabel_f1": round(float(m_f1[i]), 4),
            "multilabel_support": int(m_sup[i]),
            "threshold": round(float(thresholds[i]), 4),
        }

    return {
        "primary": {
            "accuracy": round(prim_acc, 5),
            "top2_accuracy": round(top2_acc, 5),
            "top3_accuracy": round(top3_acc, 5),
            "balanced_accuracy": round(prim_bal_acc, 5),
            "macro_f1": round(prim_macro_f1, 5),
            "weighted_f1": round(prim_weighted_f1, 5),
            "log_loss": round(prim_logloss, 5),
            "ece": round(prim_ece, 5),
        },
        "multilabel": {
            "element_accuracy": round(ml_element_acc, 5),
            "exact_subset_accuracy": round(ml_subset_acc, 5),
            "micro_f1": round(ml_micro_f1, 5),
            "macro_f1": round(ml_macro_f1, 5),
            "weighted_f1": round(ml_weighted_f1, 5),
            "samples_f1": round(ml_samples_f1, 5),
            "map_macro": round(ml_map, 5),
            "roc_auc_macro": round(ml_roc_auc, 5),
        },
        "per_class": per_class,
    }


def format_metrics_summary(name: str, metrics: dict[str, Any]) -> str:
    p = metrics["primary"]
    m = metrics["multilabel"]
    return (
        f"[{name}] "
        f"PrimAcc={p['accuracy']*100:.2f}% | Top2={p['top2_accuracy']*100:.2f}% | "
        f"PrimMacroF1={p['macro_f1']*100:.2f}% | PrimWtF1={p['weighted_f1']*100:.2f}% || "
        f"ML-ElemAcc={m['element_accuracy']*100:.2f}% | ML-Subset={m['exact_subset_accuracy']*100:.2f}% | "
        f"ML-MicroF1={m['micro_f1']*100:.2f}% | ML-MacroF1={m['macro_f1']*100:.2f}% | mAP={m['map_macro']*100:.2f}%"
    )
