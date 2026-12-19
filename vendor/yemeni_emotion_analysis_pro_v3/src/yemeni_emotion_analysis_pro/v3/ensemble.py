"""SOTA v3 Calibrated Multi-Backbone Ensembling, Per-Class Primary/Multi Blending & 3-Family Meta-Stacking.

Upgrades over v2 specifically for YEME `data_v3` (`user6`, 6 balanced classes, n_val=9,721):
1. Analytic-Gradient L-BFGS-B Global & Per-Class Simplex Blending for BOTH Primary (6) and Multi-Label (6)
   plus calibrated 11-Class Fine-Grained Hierarchical blending!
2. 3-Family 5-Fold Stratified CV Meta-Stackers strictly fitted on `validation`:
   - L2-Regularized Logistic Regression Meta-Stacker
   - Shallow Regularized LightGBM Meta-Stacker
   - Regularized Symmetric-Tree CatBoost Meta-Stacker
   All consuming 6-class teacher logits/probs + 11-class fine sub-emotion probs + cross-model disagreement
   statistics + 36 text-only Yemeni pragmatic features!
3. SuperHybrid-MetaEnsemble combining PerClass-Transformer + Logistic + LightGBM + CatBoost via Analytic L-BFGS-B.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import inspect
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from .config import V3_MODELS_DIR, V3_NUM_LABELS
from .postprocessing import fit_v3_temperature


def load_v3_model_logits(run_names: list[str], models_dir: Path = V3_MODELS_DIR) -> dict[str, dict[str, np.ndarray | None]]:
    """Load saved validation & test logits (6-class primary, 6-class multi, optional 11-class fine)."""
    loaded: dict[str, dict[str, np.ndarray | None]] = {}
    for name in run_names:
        path = models_dir / name / "logits.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing v3 logits file: {path}")
        data = np.load(path)
        loaded[name] = {
            "val_p": data["val_primary_logits"].astype(np.float64),
            "val_m": data["val_multi_logits"].astype(np.float64),
            "test_p": data["test_primary_logits"].astype(np.float64),
            "test_m": data["test_multi_logits"].astype(np.float64),
            "val_f": data["val_fine_logits"].astype(np.float64) if "val_fine_logits" in data else None,
            "test_f": data["test_fine_logits"].astype(np.float64) if "test_fine_logits" in data else None,
        }
    return loaded


def optimize_v3_blend_weights_primary(
    val_logits_list: list[np.ndarray],
    y_val_primary: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Temperature-calibrate each model, then optimize global simplex weights minimizing 6-class NLL."""
    temps = [fit_v3_temperature(lg, y_val_primary) for lg in val_logits_list]
    cal_logits = [lg / t for lg, t in zip(val_logits_list, temps)]
    m = len(cal_logits)
    if m == 1:
        return np.array([1.0], dtype=np.float64), temps

    stacked = np.stack(cal_logits, axis=0)  # [M, N, 6]
    n_samples = len(y_val_primary)
    y_onehot = np.zeros((n_samples, V3_NUM_LABELS), dtype=np.float64)
    y_onehot[np.arange(n_samples), y_val_primary] = 1.0

    def nll_and_grad(raw_w: np.ndarray) -> tuple[float, np.ndarray]:
        w = softmax(raw_w)
        blended = np.tensordot(w, stacked, axes=(0, 0))
        probs = softmax(blended, axis=1)
        probs_c = np.clip(probs, 1e-12, 1.0)
        loss = float(-np.mean(np.log(probs_c[np.arange(n_samples), y_val_primary])))
        d_blend = (probs - y_onehot) / n_samples
        g_w = np.einsum("mnc,nc->m", stacked, d_blend)
        grad = w * (g_w - float(np.dot(w, g_w)))
        return loss, grad

    res = minimize(nll_and_grad, np.zeros(m, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    return softmax(res.x), temps


def optimize_v3_per_class_primary_weights(
    cal_val_logits_list: list[np.ndarray],
    y_val_primary: np.ndarray,
    global_weights: np.ndarray,
    shrinkage: float = 0.25,
) -> np.ndarray:
    """Optimize per-class primary blend weights [6, M] minimizing 6-class NLL + L2 shrinkage to global weights."""
    m = len(cal_val_logits_list)
    if m == 1:
        return np.ones((V3_NUM_LABELS, 1), dtype=np.float64)

    stacked = np.stack(cal_val_logits_list, axis=0)  # [M, N, 6]
    n_samples = len(y_val_primary)
    y_onehot = np.zeros((n_samples, V3_NUM_LABELS), dtype=np.float64)
    y_onehot[np.arange(n_samples), y_val_primary] = 1.0
    init_raw = np.tile(np.log(np.clip(global_weights, 1e-4, 1.0)), (V3_NUM_LABELS, 1)).reshape(-1)

    def obj_and_grad(raw_flat: np.ndarray) -> tuple[float, np.ndarray]:
        raw_mat = raw_flat.reshape(V3_NUM_LABELS, m)
        w_mat = softmax(raw_mat, axis=1)  # [6, M]
        blended = np.einsum("cm,mnc->nc", w_mat, stacked)  # [N, 6]
        probs = softmax(blended, axis=1)
        probs_c = np.clip(probs, 1e-12, 1.0)
        nll = float(-np.mean(np.log(probs_c[np.arange(n_samples), y_val_primary])))
        diff = w_mat - global_weights[None, :]
        reg = shrinkage * float(np.sum(diff * diff))
        d_blend = (probs - y_onehot) / n_samples  # [N, 6]
        g_w = np.einsum("mnc,nc->cm", stacked, d_blend) + 2.0 * shrinkage * diff  # [6, M]
        dot = np.sum(w_mat * g_w, axis=1, keepdims=True)
        grad_raw = w_mat * (g_w - dot)
        return nll + reg, grad_raw.reshape(-1)

    res = minimize(obj_and_grad, init_raw, method="L-BFGS-B", jac=True, options={"maxiter": 300})
    return softmax(res.x.reshape(V3_NUM_LABELS, m), axis=1)


def optimize_v3_blend_weights_multilabel(
    val_logits_list: list[np.ndarray],
    y_val_multi: np.ndarray,
) -> np.ndarray:
    """Find optimal global simplex blend weights for 6-class multi-label logits minimizing BCE."""
    m = len(val_logits_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    stacked = np.stack(val_logits_list, axis=0)
    y = y_val_multi.astype(np.float64)
    denom = float(y.size)

    def bce_and_grad(raw_w: np.ndarray) -> tuple[float, np.ndarray]:
        w = softmax(raw_w)
        blended = np.tensordot(w, stacked, axes=(0, 0))
        loss = float(np.mean(np.maximum(blended, 0.0) - blended * y + np.log1p(np.exp(-np.abs(blended)))))
        p = expit(blended)
        d_blend = (p - y) / denom
        g_w = np.einsum("mnc,nc->m", stacked, d_blend)
        grad = w * (g_w - float(np.dot(w, g_w)))
        return loss, grad

    res = minimize(bce_and_grad, np.zeros(m, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    return softmax(res.x)


def optimize_v3_per_class_multilabel_weights(
    val_logits_list: list[np.ndarray],
    y_val_multi: np.ndarray,
    global_weights: np.ndarray,
    shrinkage: float = 0.25,
) -> np.ndarray:
    """Optimize per-class multi-label weights [6, M] with L2 shrinkage toward global weights."""
    m = len(val_logits_list)
    if m == 1:
        return np.ones((V3_NUM_LABELS, 1), dtype=np.float64)

    y = y_val_multi.astype(np.float64)
    n_samples = float(len(y))
    w_matrix = np.zeros((V3_NUM_LABELS, m), dtype=np.float64)
    init_raw = np.log(np.clip(global_weights, 1e-4, 1.0))

    for c in range(V3_NUM_LABELS):
        yc = y[:, c]
        col_stack = np.stack([lg[:, c] for lg in val_logits_list], axis=0)  # [M, N]

        def obj_and_grad(
            raw_w: np.ndarray,
            _col_stack: np.ndarray = col_stack,
            _yc: np.ndarray = yc,
        ) -> tuple[float, np.ndarray]:
            w = softmax(raw_w)
            blended = w @ _col_stack
            bce = float(np.mean(np.maximum(blended, 0.0) - blended * _yc + np.log1p(np.exp(-np.abs(blended)))))
            diff = w - global_weights
            reg = shrinkage * float(np.dot(diff, diff))
            p = expit(blended)
            g_w = (_col_stack @ (p - _yc)) / n_samples + 2.0 * shrinkage * diff
            grad = w * (g_w - float(np.dot(w, g_w)))
            return bce + reg, grad

        res = minimize(obj_and_grad, init_raw, method="L-BFGS-B", jac=True, options={"maxiter": 250})
        w_matrix[c] = softmax(res.x)
    return w_matrix


def apply_v3_per_class_weights(logits_list: list[np.ndarray], w_matrix: np.ndarray) -> np.ndarray:
    out = np.zeros_like(logits_list[0], dtype=np.float64)
    for m_idx, lg in enumerate(logits_list):
        out += lg * w_matrix[:, m_idx][None, :]
    return out


def _build_v3_meta_features(
    p_list: list[np.ndarray],
    m_list: list[np.ndarray],
    f_list: list[np.ndarray | None],
    extra: np.ndarray,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    pp_all = []
    mp_all = []
    fp_all = []
    for pl, ml, fl in zip(p_list, m_list, f_list):
        pp = softmax(pl, axis=1)
        mp = expit(ml)
        pp_all.append(pp)
        mp_all.append(mp)
        ent = -np.sum(pp * np.log(np.clip(pp, 1e-7, 1.0)), axis=1, keepdims=True)
        top2_sorted = np.sort(pp, axis=1)[:, -2:]
        margin = (top2_sorted[:, 1] - top2_sorted[:, 0])[:, None]
        parts.extend([pl, ml, pp, mp, ent, margin])
        if fl is not None:
            fp = expit(fl)
            fp_all.append(fp)

    if len(pp_all) >= 2:
        pp_stack = np.stack(pp_all, axis=0)
        mp_stack = np.stack(mp_all, axis=0)
        parts.extend([pp_stack.mean(axis=0), pp_stack.std(axis=0), mp_stack.mean(axis=0), mp_stack.std(axis=0)])
    if fp_all:
        fp_stack = np.stack(fp_all, axis=0)
        parts.extend([fp_stack.mean(axis=0), fp_stack.std(axis=0)])

    parts.append(extra)
    return np.concatenate(parts, axis=1).astype(np.float32)


def fit_v3_cv_logistic_stacker(
    val_p_list: list[np.ndarray],
    val_m_list: list[np.ndarray],
    val_f_list: list[np.ndarray | None],
    test_p_list: list[np.ndarray],
    test_m_list: list[np.ndarray],
    test_f_list: list[np.ndarray | None],
    val_extra: np.ndarray,
    test_extra: np.ndarray,
    y_val_p: np.ndarray,
    y_val_m: np.ndarray,
    n_splits: int = 5,
) -> dict[str, np.ndarray]:
    X_val = _build_v3_meta_features(val_p_list, val_m_list, val_f_list, val_extra)
    X_test = _build_v3_meta_features(test_p_list, test_m_list, test_f_list, test_extra)

    oof_p = np.zeros((len(y_val_p), V3_NUM_LABELS), dtype=np.float64)
    oof_m = np.zeros((len(y_val_p), V3_NUM_LABELS), dtype=np.float64)
    test_p = np.zeros((len(X_test), V3_NUM_LABELS), dtype=np.float64)
    test_m = np.zeros((len(X_test), V3_NUM_LABELS), dtype=np.float64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(X_val, y_val_p):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_val[tr_idx])
        X_va_s = scaler.transform(X_val[va_idx])
        X_te_s = scaler.transform(X_test)

        meta_p = LogisticRegression(C=0.04, max_iter=500, solver="lbfgs", random_state=42)
        meta_p.fit(X_tr_s, y_val_p[tr_idx])
        oof_p[va_idx] = meta_p.decision_function(X_va_s)
        test_p += meta_p.decision_function(X_te_s) / n_splits

        meta_m = OneVsRestClassifier(
            LogisticRegression(C=0.04, max_iter=400, solver="lbfgs", random_state=42),
            n_jobs=-1,
        )
        meta_m.fit(X_tr_s, y_val_m[tr_idx].astype(np.int8))
        oof_m[va_idx] = meta_m.decision_function(X_va_s)
        test_m += meta_m.decision_function(X_te_s) / n_splits

    return {
        "oof_primary_logits": oof_p,
        "oof_multi_logits": oof_m,
        "test_primary_logits": test_p,
        "test_multi_logits": test_m,
    }


def fit_v3_cv_lgbm_stacker(
    val_p_list: list[np.ndarray],
    val_m_list: list[np.ndarray],
    val_f_list: list[np.ndarray | None],
    test_p_list: list[np.ndarray],
    test_m_list: list[np.ndarray],
    test_f_list: list[np.ndarray | None],
    val_extra: np.ndarray,
    test_extra: np.ndarray,
    y_val_p: np.ndarray,
    y_val_m: np.ndarray,
    n_splits: int = 5,
) -> dict[str, np.ndarray]:
    X_val = _build_v3_meta_features(val_p_list, val_m_list, val_f_list, val_extra)
    X_test = _build_v3_meta_features(test_p_list, test_m_list, test_f_list, test_extra)

    oof_p = np.zeros((len(y_val_p), V3_NUM_LABELS), dtype=np.float64)
    oof_m = np.zeros((len(y_val_p), V3_NUM_LABELS), dtype=np.float64)
    test_p = np.zeros((len(X_test), V3_NUM_LABELS), dtype=np.float64)
    test_m = np.zeros((len(X_test), V3_NUM_LABELS), dtype=np.float64)

    _lgb_uses_eval_xy = "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters

    def _fit_lgb(clf: lgb.LGBMClassifier, x_tr, y_tr, x_va, y_va, patience: int) -> None:
        if _lgb_uses_eval_xy:
            clf.fit(x_tr, y_tr, eval_X=x_va, eval_y=y_va, callbacks=[lgb.early_stopping(patience, verbose=False)])
        else:
            clf.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], callbacks=[lgb.early_stopping(patience, verbose=False)])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_val, y_val_p)):
        X_tr, X_va = X_val[tr_idx], X_val[va_idx]

        clf_p = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=V3_NUM_LABELS,
            n_estimators=240,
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
        _fit_lgb(clf_p, X_tr, y_val_p[tr_idx], X_va, y_val_p[va_idx], patience=25)
        oof_p[va_idx] = clf_p.predict(X_va, raw_score=True)
        test_p += clf_p.predict(X_test, raw_score=True) / n_splits

        for c in range(V3_NUM_LABELS):
            clf_c = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=200,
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
            _fit_lgb(clf_c, X_tr, y_val_m[tr_idx, c].astype(np.int8), X_va, y_val_m[va_idx, c].astype(np.int8), patience=20)
            oof_m[va_idx, c] = clf_c.predict(X_va, raw_score=True)
            test_m[:, c] += clf_c.predict(X_test, raw_score=True) / n_splits

    return {
        "oof_primary_logits": oof_p,
        "oof_multi_logits": oof_m,
        "test_primary_logits": test_p,
        "test_multi_logits": test_m,
    }


def fit_v3_cv_catboost_stacker(
    val_p_list: list[np.ndarray],
    val_m_list: list[np.ndarray],
    val_f_list: list[np.ndarray | None],
    test_p_list: list[np.ndarray],
    test_m_list: list[np.ndarray],
    test_f_list: list[np.ndarray | None],
    val_extra: np.ndarray,
    test_extra: np.ndarray,
    y_val_p: np.ndarray,
    y_val_m: np.ndarray,
    n_splits: int = 5,
) -> dict[str, np.ndarray]:
    """5-Fold Stratified CV Regularized Symmetric-Tree CatBoost Meta-Stacker (orthogonal to LightGBM)."""
    X_val = _build_v3_meta_features(val_p_list, val_m_list, val_f_list, val_extra)
    X_test = _build_v3_meta_features(test_p_list, test_m_list, test_f_list, test_extra)

    oof_p = np.zeros((len(y_val_p), V3_NUM_LABELS), dtype=np.float64)
    oof_m = np.zeros((len(y_val_p), V3_NUM_LABELS), dtype=np.float64)
    test_p = np.zeros((len(X_test), V3_NUM_LABELS), dtype=np.float64)
    test_m = np.zeros((len(X_test), V3_NUM_LABELS), dtype=np.float64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_val, y_val_p)):
        X_tr, X_va = X_val[tr_idx], X_val[va_idx]

        cb_p = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=260,
            learning_rate=0.045,
            depth=4,
            rsm=0.5,
            l2_leaf_reg=8.0,
            random_seed=42 + fold,
            thread_count=-1,
            allow_writing_files=False,
            verbose=False,
        )
        cb_p.fit(X_tr, y_val_p[tr_idx], eval_set=(X_va, y_val_p[va_idx]), early_stopping_rounds=25, verbose=False)
        oof_p[va_idx] = cb_p.predict(X_va, prediction_type="RawFormulaVal")
        test_p += cb_p.predict(X_test, prediction_type="RawFormulaVal") / n_splits

        for c in range(V3_NUM_LABELS):
            cb_c = CatBoostClassifier(
                loss_function="Logloss",
                iterations=200,
                learning_rate=0.045,
                depth=4,
                rsm=0.5,
                l2_leaf_reg=8.0,
                random_seed=200 + fold * 20 + c,
                thread_count=-1,
                allow_writing_files=False,
                verbose=False,
            )
            cb_c.fit(
                X_tr,
                y_val_m[tr_idx, c].astype(np.int8),
                eval_set=(X_va, y_val_m[va_idx, c].astype(np.int8)),
                early_stopping_rounds=25,
                verbose=False,
            )
            oof_m[va_idx, c] = cb_c.predict(X_va, prediction_type="RawFormulaVal")
            test_m[:, c] += cb_c.predict(X_test, prediction_type="RawFormulaVal") / n_splits

    return {
        "oof_primary_logits": oof_p,
        "oof_multi_logits": oof_m,
        "test_primary_logits": test_p,
        "test_multi_logits": test_m,
    }
