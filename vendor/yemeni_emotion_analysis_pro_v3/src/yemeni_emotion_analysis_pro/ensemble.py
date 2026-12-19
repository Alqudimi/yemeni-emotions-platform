"""SOTA v2.0 Calibrated Multi-Backbone Ensembling, Per-Class Blending & Non-Linear Meta-Stacking.

Strict zero-leakage protocol on YEME v1.1:
- All global/per-class blend weights, temperature scaling, logit-adjustment tau,
  Logistic & LightGBM 5-fold CV meta-stackers, and per-class thresholds are fitted
  EXCLUSIVELY on `validation` (n = 8,630).
- Held-out `test` (n = 8,669) is evaluated strictly once using frozen validation parameters.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import inspect

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from .config import MODELS_DIR, NUM_LABELS
from .postprocessing import fit_temperature


def load_model_logits(run_names: list[str], models_dir: Path = MODELS_DIR) -> dict[str, dict[str, np.ndarray]]:
    """Load saved validation & test logits for each trained model run."""
    loaded: dict[str, dict[str, np.ndarray]] = {}
    for name in run_names:
        path = models_dir / name / "logits.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing logits file: {path}")
        data = np.load(path)
        loaded[name] = {
            "val_p": data["val_primary_logits"].astype(np.float64),
            "val_m": data["val_multi_logits"].astype(np.float64),
            "test_p": data["test_primary_logits"].astype(np.float64),
            "test_m": data["test_multi_logits"].astype(np.float64),
        }
    return loaded


def optimize_blend_weights_primary(
    val_logits_list: list[np.ndarray],
    y_val_primary: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Temperature-calibrate each model individually, then find optimal simplex blend weights minimizing NLL.

    Uses exact analytic-gradient L-BFGS-B so optimization converges cleanly even with 10-20+ diverse teachers.
    """
    temps = [fit_temperature(lg, y_val_primary) for lg in val_logits_list]
    cal_logits = [lg / t for lg, t in zip(val_logits_list, temps)]
    m = len(cal_logits)
    if m == 1:
        return np.array([1.0], dtype=np.float64), temps

    stacked = np.stack(cal_logits, axis=0)  # [M, N, C]
    n_samples = len(y_val_primary)
    y_onehot = np.zeros((n_samples, NUM_LABELS), dtype=np.float64)
    y_onehot[np.arange(n_samples), y_val_primary] = 1.0

    def nll_and_grad(raw_w: np.ndarray) -> tuple[float, np.ndarray]:
        w = softmax(raw_w)
        blended = np.tensordot(w, stacked, axes=(0, 0))  # [N, C]
        probs = softmax(blended, axis=1)
        probs_c = np.clip(probs, 1e-12, 1.0)
        loss = float(-np.mean(np.log(probs_c[np.arange(n_samples), y_val_primary])))
        d_blend = (probs - y_onehot) / n_samples  # [N, C]
        g_w = np.einsum("mnc,nc->m", stacked, d_blend)  # [M]
        grad = w * (g_w - float(np.dot(w, g_w)))
        return loss, grad

    res = minimize(nll_and_grad, np.zeros(m, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    weights = softmax(res.x)
    return weights, temps


def optimize_blend_weights_multilabel(
    val_logits_list: list[np.ndarray],
    y_val_multi: np.ndarray,
) -> np.ndarray:
    """Find optimal simplex blend weights for multi-label logits minimizing binary log-loss (analytic L-BFGS-B)."""
    m = len(val_logits_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    stacked = np.stack(val_logits_list, axis=0)  # [M, N, C]
    y = y_val_multi.astype(np.float64)
    denom = float(y.size)

    def bce_and_grad(raw_w: np.ndarray) -> tuple[float, np.ndarray]:
        w = softmax(raw_w)
        blended = np.tensordot(w, stacked, axes=(0, 0))  # [N, C]
        # Numerically stable BCE: max(x, 0) - x*y + log(1 + exp(-|x|))
        loss = float(np.mean(np.maximum(blended, 0.0) - blended * y + np.log1p(np.exp(-np.abs(blended)))))
        p = expit(blended)
        d_blend = (p - y) / denom
        g_w = np.einsum("mnc,nc->m", stacked, d_blend)
        grad = w * (g_w - float(np.dot(w, g_w)))
        return loss, grad

    res = minimize(bce_and_grad, np.zeros(m, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    return softmax(res.x)


def optimize_per_class_multilabel_weights(
    val_logits_list: list[np.ndarray],
    y_val_multi: np.ndarray,
    global_weights: np.ndarray,
    shrinkage: float = 0.35,
) -> np.ndarray:
    """Optimize per-class blend weights [C, M] with L2 shrinkage toward global weights using analytic L-BFGS-B."""
    m = len(val_logits_list)
    if m == 1:
        return np.ones((NUM_LABELS, 1), dtype=np.float64)

    y = y_val_multi.astype(np.float64)
    n_samples = float(len(y))
    w_matrix = np.zeros((NUM_LABELS, m), dtype=np.float64)
    init_raw = np.log(np.clip(global_weights, 1e-4, 1.0))

    for c in range(NUM_LABELS):
        yc = y[:, c]
        n_pos = float(yc.sum())
        if n_pos < 35:
            w_matrix[c] = global_weights
            continue
        col_stack = np.stack([lg[:, c] for lg in val_logits_list], axis=0)  # [M, N]

        def obj_and_grad(raw_w: np.ndarray) -> tuple[float, np.ndarray]:
            w = softmax(raw_w)
            blended = w @ col_stack  # [N]
            bce = float(np.mean(np.maximum(blended, 0.0) - blended * yc + np.log1p(np.exp(-np.abs(blended)))))
            diff = w - global_weights
            reg = shrinkage * float(np.dot(diff, diff))
            p = expit(blended)
            g_w = (col_stack @ (p - yc)) / n_samples + 2.0 * shrinkage * diff
            grad = w * (g_w - float(np.dot(w, g_w)))
            return bce + reg, grad

        res = minimize(obj_and_grad, init_raw, method="L-BFGS-B", jac=True, options={"maxiter": 250})
        w_matrix[c] = softmax(res.x)
    return w_matrix


def apply_per_class_weights(logits_list: list[np.ndarray], w_matrix: np.ndarray) -> np.ndarray:
    """Apply per-class weights [C, M] to list of M logit arrays [N, C]."""
    out = np.zeros_like(logits_list[0], dtype=np.float64)
    for m_idx, lg in enumerate(logits_list):
        out += lg * w_matrix[:, m_idx][None, :]
    return out


def _build_meta_features(
    p_list: list[np.ndarray],
    m_list: list[np.ndarray],
    extra: np.ndarray,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    pp_all = []
    mp_all = []
    for pl, ml in zip(p_list, m_list):
        pp = softmax(pl, axis=1)
        mp = expit(ml)
        pp_all.append(pp)
        mp_all.append(mp)
        ent = -np.sum(pp * np.log(np.clip(pp, 1e-7, 1.0)), axis=1, keepdims=True)
        top2_sorted = np.sort(pp, axis=1)[:, -2:]
        margin = (top2_sorted[:, 1] - top2_sorted[:, 0])[:, None]
        parts.extend([pl, ml, pp, mp, ent, margin])

    # Cross-model agreement / disagreement statistics (mean & std across models)
    if len(pp_all) >= 2:
        pp_stack = np.stack(pp_all, axis=0)
        mp_stack = np.stack(mp_all, axis=0)
        parts.extend([pp_stack.mean(axis=0), pp_stack.std(axis=0), mp_stack.mean(axis=0), mp_stack.std(axis=0)])

    parts.append(extra)
    return np.concatenate(parts, axis=1).astype(np.float32)


def fit_cv_meta_stacker(
    val_p_list: list[np.ndarray],
    val_m_list: list[np.ndarray],
    test_p_list: list[np.ndarray],
    test_m_list: list[np.ndarray],
    val_extra_feats: np.ndarray,
    test_extra_feats: np.ndarray,
    y_val_p: np.ndarray,
    y_val_m: np.ndarray,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Train a heavily regularized L2 Logistic Meta-Stacker via 5-fold Stratified CV on validation."""
    X_val = _build_meta_features(val_p_list, val_m_list, val_extra_feats)
    X_test = _build_meta_features(test_p_list, test_m_list, test_extra_feats)

    oof_p_logits = np.zeros((len(y_val_p), NUM_LABELS), dtype=np.float64)
    oof_m_logits = np.zeros((len(y_val_p), NUM_LABELS), dtype=np.float64)
    test_p_logits = np.zeros((len(X_test), NUM_LABELS), dtype=np.float64)
    test_m_logits = np.zeros((len(X_test), NUM_LABELS), dtype=np.float64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(X_val, y_val_p):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_val[tr_idx])
        X_va_s = scaler.transform(X_val[va_idx])
        X_te_s = scaler.transform(X_test)

        meta_p = LogisticRegression(C=0.04, max_iter=500, solver="lbfgs", random_state=42)
        meta_p.fit(X_tr_s, y_val_p[tr_idx])
        oof_p_logits[va_idx] = meta_p.decision_function(X_va_s)
        test_p_logits += meta_p.decision_function(X_te_s) / n_splits

        meta_m = OneVsRestClassifier(
            LogisticRegression(C=0.04, max_iter=400, solver="lbfgs", random_state=42),
            n_jobs=-1,
        )
        meta_m.fit(X_tr_s, y_val_m[tr_idx].astype(np.int8))
        oof_m_logits[va_idx] = meta_m.decision_function(X_va_s)
        test_m_logits += meta_m.decision_function(X_te_s) / n_splits

    return {
        "oof_primary_logits": oof_p_logits,
        "oof_multi_logits": oof_m_logits,
        "test_primary_logits": test_p_logits,
        "test_multi_logits": test_m_logits,
    }


def fit_cv_lgbm_stacker(
    val_p_list: list[np.ndarray],
    val_m_list: list[np.ndarray],
    test_p_list: list[np.ndarray],
    test_m_list: list[np.ndarray],
    val_extra_feats: np.ndarray,
    test_extra_feats: np.ndarray,
    y_val_p: np.ndarray,
    y_val_m: np.ndarray,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Train a heavily regularized shallow LightGBM Meta-Stacker via 5-fold Stratified CV on validation.

    Captures non-linear cross-model disagreement & Yemeni pragmatic/emoji interaction rules.
    """
    X_val = _build_meta_features(val_p_list, val_m_list, val_extra_feats)
    X_test = _build_meta_features(test_p_list, test_m_list, test_extra_feats)

    oof_p_logits = np.zeros((len(y_val_p), NUM_LABELS), dtype=np.float64)
    oof_m_logits = np.zeros((len(y_val_p), NUM_LABELS), dtype=np.float64)
    test_p_logits = np.zeros((len(X_test), NUM_LABELS), dtype=np.float64)
    test_m_logits = np.zeros((len(X_test), NUM_LABELS), dtype=np.float64)

    _lgb_uses_eval_xy = "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters

    def _fit_lgb(clf: lgb.LGBMClassifier, x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, patience: int) -> None:
        if _lgb_uses_eval_xy:
            clf.fit(x_tr, y_tr, eval_X=x_va, eval_y=y_va, callbacks=[lgb.early_stopping(patience, verbose=False)])
        else:
            clf.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], callbacks=[lgb.early_stopping(patience, verbose=False)])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_val, y_val_p)):
        X_tr, X_va = X_val[tr_idx], X_val[va_idx]
        y_tr_p, y_va_p = y_val_p[tr_idx], y_val_p[va_idx]

        clf_p = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_LABELS,
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=35,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.5,
            reg_lambda=5.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        _fit_lgb(clf_p, X_tr, y_tr_p, X_va, y_va_p, patience=25)
        oof_p_logits[va_idx] = clf_p.predict(X_va, raw_score=True)
        test_p_logits += clf_p.predict(X_test, raw_score=True) / n_splits

        # Per-class shallow binary LGBM for multi-label head
        for c in range(NUM_LABELS):
            y_tr_c = y_val_m[tr_idx, c].astype(np.int8)
            y_va_c = y_val_m[va_idx, c].astype(np.int8)
            clf_c = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=180,
                learning_rate=0.03,
                num_leaves=12,
                max_depth=3,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=1.5,
                reg_lambda=5.0,
                random_state=100 + fold * 20 + c,
                n_jobs=-1,
                verbose=-1,
            )
            _fit_lgb(clf_c, X_tr, y_tr_c, X_va, y_va_c, patience=20)
            oof_m_logits[va_idx, c] = clf_c.predict(X_va, raw_score=True)
            test_m_logits[:, c] += clf_c.predict(X_test, raw_score=True) / n_splits

    return {
        "oof_primary_logits": oof_p_logits,
        "oof_multi_logits": oof_m_logits,
        "test_primary_logits": test_p_logits,
        "test_multi_logits": test_m_logits,
    }
