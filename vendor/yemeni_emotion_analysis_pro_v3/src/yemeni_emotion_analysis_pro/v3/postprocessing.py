"""SOTA v3 Post-Processing for Balanced 6-Class YEME v3 (`user6`):
- Scalar Temperature Scaling minimizing 6-class NLL
- CV-Guarded Per-Class Logit Bias vs. Single-Scalar Logit Adjustment (Menon et al.)
- Hierarchical Noisy-OR Fine-to-Coarse Fusion (combining Primary + Multi-Label + 11-Sub-Emotion heads)
- Fine-Grained 3-Round Coordinate-Ascent Per-Class Multi-Label Threshold Optimization

Strictly fitted ONLY on `validation` (n=9,721; ~1,500-1,850 samples per class) for zero test leakage.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

from .config import V3_COARSE_TO_FINE_INDICES, V3_NEUTRAL_IDX, V3_NUM_LABELS
from .evaluation import decode_v3_multilabel_with_constraints


def compute_v3_class_log_priors(y_primary: np.ndarray, num_labels: int = V3_NUM_LABELS) -> np.ndarray:
    counts = np.bincount(y_primary, minlength=num_labels).astype(np.float64)
    priors = np.maximum(counts, 1.0) / np.maximum(counts.sum(), 1.0)
    return np.log(priors).astype(np.float64)


def fine_logits_to_coarse_probs(fine_logits: np.ndarray) -> np.ndarray:
    """Aggregate 11 fine-grained sub-emotion logits into 6 coarse probabilities via exact noisy-OR."""
    fine_p = np.clip(expit(fine_logits.astype(np.float64)), 1e-7, 1.0 - 1e-7)
    n = fine_p.shape[0]
    coarse_p = np.zeros((n, V3_NUM_LABELS), dtype=np.float64)
    for c_idx, f_indices in enumerate(V3_COARSE_TO_FINE_INDICES):
        if len(f_indices) == 1:
            coarse_p[:, c_idx] = fine_p[:, f_indices[0]]
        else:
            coarse_p[:, c_idx] = 1.0 - np.prod(1.0 - fine_p[:, f_indices], axis=1)
    return np.clip(coarse_p, 0.0, 1.0)


def fit_v3_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing 6-class NLL on validation logits."""

    def objective(t: float) -> float:
        probs = softmax(logits / t, axis=1)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        probs = probs / probs.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, probs, labels=list(range(V3_NUM_LABELS))))

    res = minimize_scalar(objective, bounds=(0.3, 4.0), method="bounded")
    return float(res.x)


def apply_v3_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits / max(temperature, 1e-4), axis=1)


def apply_v3_primary_postproc(
    logits: np.ndarray,
    temperature: float,
    logit_adjust_tau: float = 0.0,
    class_log_priors: np.ndarray | None = None,
    class_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Apply temperature scaling + optional logit adjustment or CV-validated per-class bias."""
    scaled = logits.astype(np.float64) / max(temperature, 1e-4)
    if class_bias is not None:
        scaled = scaled + np.asarray(class_bias, dtype=np.float64)[None, :]
    elif logit_adjust_tau > 0.0 and class_log_priors is not None:
        scaled = scaled - logit_adjust_tau * np.asarray(class_log_priors, dtype=np.float64)[None, :]
    return softmax(scaled, axis=1)


def _fast_prim_acc_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Exact, ultra-fast NumPy primary accuracy + macro-F1 for 6-class labels."""
    acc = float(np.mean(y_true == y_pred))
    f1_sum = 0.0
    for c in range(V3_NUM_LABELS):
        t_c = y_true == c
        p_c = y_pred == c
        tp = int(np.sum(t_c & p_c))
        denom = int(np.sum(t_c)) + int(np.sum(p_c))
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
    return acc, f1_sum / V3_NUM_LABELS


def _fast_ml_macro_micro_f1(y_true_int: np.ndarray, y_pred_int: np.ndarray) -> tuple[float, float]:
    """Exact, ultra-fast NumPy multi-label macro-F1 & micro-F1 (identical to sklearn zero_division=0)."""
    tp = np.sum((y_true_int == 1) & (y_pred_int == 1), axis=0).astype(np.float64)
    denom = np.sum(y_true_int == 1, axis=0).astype(np.float64) + np.sum(y_pred_int == 1, axis=0).astype(np.float64)
    per_c = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    mac = float(np.mean(per_c))
    tot_denom = float(np.sum(denom))
    mic = float((2.0 * np.sum(tp)) / tot_denom) if tot_denom > 0.0 else 0.0
    return mac, mic


def _fit_coordinate_class_bias(
    scaled_logits: np.ndarray,
    y_true: np.ndarray,
    n_rounds: int = 2,
    max_abs_bias: float = 0.35,
    l2_reg: float = 0.015,
) -> np.ndarray:
    """Fit regularized 6-class additive logit biases maximizing 0.5*Acc + 0.5*MacroF1 - l2*||b||^2."""
    bias = np.zeros(V3_NUM_LABELS, dtype=np.float64)
    grid = np.linspace(-max_abs_bias, max_abs_bias, 29)

    def _obj(b: np.ndarray) -> float:
        pred = (scaled_logits + b[None, :]).argmax(axis=1)
        acc, mf1 = _fast_prim_acc_macro_f1(y_true, pred)
        return 0.50 * acc + 0.50 * mf1 - l2_reg * float(np.dot(b, b))

    best_sc = _obj(bias)
    for _ in range(n_rounds):
        improved = False
        for c in range(V3_NUM_LABELS):
            orig = bias[c]
            best_v = orig
            for v in grid:
                bias[c] = float(v)
                sc = _obj(bias)
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_v = float(v)
                    improved = True
            bias[c] = best_v
        if not improved:
            break
    # Zero-mean center biases (shift-invariant under argmax/softmax)
    bias = bias - bias.mean()
    return bias


def fit_v3_primary_calibration(
    val_logits: np.ndarray,
    y_val_primary: np.ndarray,
    temperature: float,
    class_log_priors: np.ndarray,
) -> tuple[float, list[float] | None]:
    """CV-guarded comparison on validation between:
    (1) Raw calibrated logits (tau=0, bias=None)
    (2) Single-scalar Menon logit adjustment tau
    (3) Regularized 6-class additive bias vector (validated via 5-fold OOF CV inside validation!)
    Returns (best_tau, best_class_bias_or_None).
    """
    scaled = val_logits.astype(np.float64) / max(temperature, 1e-4)
    base_acc, base_mf1 = _fast_prim_acc_macro_f1(y_val_primary, scaled.argmax(axis=1))
    base_score = 0.50 * base_acc + 0.50 * base_mf1

    # Candidate A: 5-fold OOF CV check for scalar tau
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tau_grid = np.linspace(0.0, 0.35, 36)
    oof_tau_pred = np.zeros_like(y_val_primary)
    fold_taus = []
    for tr_i, va_i in skf.split(scaled, y_val_primary):
        best_t, best_s = 0.0, -1.0
        for t in tau_grid:
            p = (scaled[tr_i] - t * class_log_priors[None, :]).argmax(axis=1)
            a, m = _fast_prim_acc_macro_f1(y_val_primary[tr_i], p)
            s = 0.50 * a + 0.50 * m
            if s > best_s + 1e-6:
                best_s = s
                best_t = float(t)
        fold_taus.append(best_t)
        oof_tau_pred[va_i] = (scaled[va_i] - best_t * class_log_priors[None, :]).argmax(axis=1)
    ta, tm = _fast_prim_acc_macro_f1(y_val_primary, oof_tau_pred)
    oof_tau_score = 0.50 * ta + 0.50 * tm

    # Candidate B: 5-fold OOF CV check for regularized 6-class bias
    oof_bias_pred = np.zeros_like(y_val_primary)
    fold_biases = []
    for tr_i, va_i in skf.split(scaled, y_val_primary):
        b = _fit_coordinate_class_bias(scaled[tr_i], y_val_primary[tr_i], n_rounds=2)
        fold_biases.append(b)
        oof_bias_pred[va_i] = (scaled[va_i] + b[None, :]).argmax(axis=1)
    ba, bm = _fast_prim_acc_macro_f1(y_val_primary, oof_bias_pred)
    oof_bias_score = 0.50 * ba + 0.50 * bm

    # Require genuine OOF improvement (> 0.0003) before applying post-hoc shift
    if oof_bias_score > max(base_score, oof_tau_score) + 3e-4:
        avg_bias = np.mean(fold_biases, axis=0)
        avg_bias = avg_bias - avg_bias.mean()
        return 0.0, [round(float(x), 5) for x in avg_bias]
    if oof_tau_score > base_score + 3e-4:
        return float(np.median(fold_taus)), None
    return 0.0, None


def fuse_v3_multi_probs(
    primary_probs: np.ndarray,
    multi_probs: np.ndarray,
    alpha_prim: float = 0.15,
    fine_coarse_probs: np.ndarray | None = None,
    alpha_fine: float = 0.0,
) -> np.ndarray:
    """Convexly fuse multi-label probabilities with calibrated primary probs and optional hierarchical fine probs."""
    if fine_coarse_probs is None or alpha_fine <= 0.0:
        w_m = max(0.0, 1.0 - alpha_prim)
        fused = w_m * multi_probs + alpha_prim * primary_probs
    else:
        w_m = max(0.0, 1.0 - alpha_prim - alpha_fine)
        fused = w_m * multi_probs + alpha_prim * primary_probs + alpha_fine * fine_coarse_probs
    fused[:, V3_NEUTRAL_IDX] = primary_probs[:, V3_NEUTRAL_IDX]
    return np.clip(fused, 0.0, 1.0)


def tune_v3_thresholds(
    primary_probs: np.ndarray,
    multi_probs: np.ndarray,
    y_multi_true: np.ndarray,
    n_rounds: int = 3,
) -> np.ndarray:
    """Fine-grained coordinate ascent per-class threshold tuning on validation (vectorized NumPy, ~50x faster)."""
    y_true_int = y_multi_true.astype(np.int8)
    thresholds = np.full(V3_NUM_LABELS, 0.48, dtype=np.float32)
    init_grid = np.linspace(0.15, 0.85, 36)

    for c in range(V3_NUM_LABELS):
        if c == V3_NEUTRAL_IDX:
            thresholds[c] = 0.5
            continue
        best_t = 0.48
        best_f1 = -1.0
        col_true = y_true_int[:, c] == 1
        col_prob = multi_probs[:, c]
        t_sum = float(np.sum(col_true))
        for t in init_grid:
            pred_c = col_prob >= t
            tp = float(np.sum(col_true & pred_c))
            denom = t_sum + float(np.sum(pred_c))
            score = (2.0 * tp / denom) if denom > 0.0 else 0.0
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds[c] = best_t

    def _eval_obj(th: np.ndarray) -> float:
        _, pred = decode_v3_multilabel_with_constraints(
            primary_probs, multi_probs, th, enforce_primary_in_multi=True
        )
        mac, mic = _fast_ml_macro_micro_f1(y_true_int, pred)
        return float(0.50 * mac + 0.50 * mic)

    best_score = _eval_obj(thresholds)
    fine_grid = np.linspace(0.16, 0.84, 35)
    for _ in range(n_rounds):
        improved = False
        for c in range(V3_NUM_LABELS):
            if c == V3_NEUTRAL_IDX:
                continue
            orig_t = thresholds[c]
            best_t = orig_t
            for t in fine_grid:
                thresholds[c] = float(t)
                sc = _eval_obj(thresholds)
                if sc > best_score + 1e-6:
                    best_score = sc
                    best_t = float(t)
                    improved = True
            thresholds[c] = best_t
        if not improved:
            break

    return thresholds


def optimize_v3_postprocessing(
    val_primary_logits: np.ndarray,
    val_multi_logits: np.ndarray,
    y_val_primary: np.ndarray,
    y_val_multi: np.ndarray,
    class_log_priors: np.ndarray | None = None,
    val_fine_logits: np.ndarray | None = None,
    tune_primary_shift: bool = True,
) -> dict[str, object]:
    """Fit temperature, CV-guarded primary calibration, hierarchical fusion weights, and thresholds strictly on val."""
    if class_log_priors is None:
        class_log_priors = compute_v3_class_log_priors(y_val_primary)

    temp = fit_v3_temperature(val_primary_logits, y_val_primary)
    if tune_primary_shift:
        tau, class_bias = fit_v3_primary_calibration(
            val_primary_logits, y_val_primary, temp, class_log_priors
        )
    else:
        tau, class_bias = 0.0, None

    cal_prim_probs = apply_v3_temperature(val_primary_logits, temp)
    adj_prim_probs = apply_v3_primary_postproc(
        val_primary_logits, temp, tau, class_log_priors, class_bias=class_bias
    )
    raw_multi_probs = expit(val_multi_logits)
    fine_coarse = fine_logits_to_coarse_probs(val_fine_logits) if val_fine_logits is not None else None

    alpha_fine_grid = [0.0, 0.10, 0.20, 0.30] if fine_coarse is not None else [0.0]
    alpha_prim_grid = [0.0, 0.10, 0.20, 0.30]

    best_alpha_prim = 0.0
    best_alpha_fine = 0.0
    best_th = np.full(V3_NUM_LABELS, 0.5, dtype=np.float32)
    best_score = -1.0
    y_int = y_val_multi.astype(np.int8)

    for ap in alpha_prim_grid:
        for af in alpha_fine_grid:
            if ap + af > 0.65:
                continue
            fused = fuse_v3_multi_probs(cal_prim_probs, raw_multi_probs, alpha_prim=ap, fine_coarse_probs=fine_coarse, alpha_fine=af)
            th = tune_v3_thresholds(adj_prim_probs, fused, y_val_multi, n_rounds=2)
            _, pred = decode_v3_multilabel_with_constraints(
                adj_prim_probs, fused, th, enforce_primary_in_multi=True
            )
            sc = 0.50 * f1_score(y_int, pred, average="macro", zero_division=0) + 0.50 * f1_score(
                y_int, pred, average="micro", zero_division=0
            )
            if sc > best_score + 1e-6:
                best_score = sc
                best_alpha_prim = ap
                best_alpha_fine = af
                best_th = th.copy()

    # Final 3-round polish on winning fusion weights
    fused_best = fuse_v3_multi_probs(
        cal_prim_probs, raw_multi_probs, alpha_prim=best_alpha_prim, fine_coarse_probs=fine_coarse, alpha_fine=best_alpha_fine
    )
    best_th = tune_v3_thresholds(adj_prim_probs, fused_best, y_val_multi, n_rounds=3)

    return {
        "temperature": float(temp),
        "logit_adjust_tau": float(tau),
        "class_bias": class_bias,
        "class_log_priors": [round(float(x), 6) for x in class_log_priors],
        "fusion_alpha": float(best_alpha_prim),
        "fine_fusion_alpha": float(best_alpha_fine),
        "thresholds": [round(float(x), 5) for x in best_th.tolist()],
    }
