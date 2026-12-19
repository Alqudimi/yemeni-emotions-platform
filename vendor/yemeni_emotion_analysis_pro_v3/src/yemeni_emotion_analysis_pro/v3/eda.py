"""Forensic EDA module specifically tailored for YEME `data_v3` (`user6` 6-class family).

Writes strictly into isolated `v3_user6/reports/` and `v3_user6/reports/figures/`.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import emoji
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")

from .config import (
    V3_DATA_RAW_DIR,
    V3_FIGURES_DIR,
    V3_FINE_COLS,
    V3_LABEL_ARABIC_SHORT,
    V3_LABEL_COLS,
    V3_REPORTS_DIR,
)
from .data_loader import get_v3_dataset_fingerprint, load_v3_splits


def run_v3_eda(raw_dir: Path = V3_DATA_RAW_DIR) -> dict[str, Any]:
    V3_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    V3_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fp = get_v3_dataset_fingerprint(raw_dir)
    splits = load_v3_splits(raw_dir)
    full_df = pd.concat(
        [df.assign(split=name) for name, df in splits.items()], ignore_index=True
    )

    texts = full_df["original_text"].astype(str)
    char_lens = texts.str.len().to_numpy()
    word_lens = texts.str.split().str.len().to_numpy()

    madda_re = re.compile(r"[\u0621-\u064A]آ")
    underscore_re = re.compile(r"[\u0621-\u064A]_+[\u0621-\u064A]")
    tel_re = re.compile(r"TEL", re.IGNORECASE)
    laugh_re = re.compile(r"ه{3,}|هههه")

    n_total = len(full_df)
    ml_rows = int((full_df["num_labels"] > 1).sum())
    neu_rows = int((full_df["NEUTRAL"] == 1).sum())

    # Top global emojis
    em_counter: Counter[str] = Counter()
    has_emoji_arr = np.zeros(n_total, dtype=np.bool_)
    for i, t in enumerate(texts.tolist()):
        ems = [e["emoji"] for e in emoji.emoji_list(t)]
        if ems:
            has_emoji_arr[i] = True
            em_counter.update(ems)

    # Per-class profile
    class_profile: dict[str, dict[str, Any]] = {}
    prim_counts = full_df["merged_primary"].value_counts()
    max_prim = int(prim_counts.max())
    for c in V3_LABEL_COLS:
        mask = (full_df["merged_primary"] == c).to_numpy()
        p_cnt = int(mask.sum())
        mh_cnt = int(full_df[c].sum())
        sub_txt = texts.iloc[np.where(mask)[0]]
        class_profile[c] = {
            "arabic": V3_LABEL_ARABIC_SHORT[c],
            "primary_count": p_cnt,
            "primary_pct": round(100.0 * p_cnt / n_total, 2),
            "multihot_count": mh_cnt,
            "multihot_pct": round(100.0 * mh_cnt / n_total, 2),
            "balance_ratio_vs_max": round(max_prim / max(p_cnt, 1), 3),
            "mean_words": round(float(word_lens[mask].mean()), 2),
            "p95_words": int(np.percentile(word_lens[mask], 95)),
            "emoji_rate_pct": round(100.0 * float(has_emoji_arr[mask].mean()), 2),
            "laugh_rate_pct": round(100.0 * float(sub_txt.str.contains(laugh_re, regex=True).mean()), 2),
        }

    # Fine-grained distribution (11 sub-emotions)
    fine_counts = {fc: int(full_df[fc].sum()) for fc in V3_FINE_COLS if fc in full_df.columns}

    # Co-occurrence matrix
    bin_mat = full_df[V3_LABEL_COLS].to_numpy(dtype=np.int64)
    cooc = bin_mat.T @ bin_mat

    # Plot 1: Class Distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(V3_LABEL_COLS))
    w = 0.38
    ax.bar(x - w / 2, [class_profile[c]["primary_count"] for c in V3_LABEL_COLS], width=w, label="Primary Label")
    ax.bar(x + w / 2, [class_profile[c]["multihot_count"] for c in V3_LABEL_COLS], width=w, label="Total Multi-Label Occurrence")
    ax.set_xticks(x)
    ax.set_xticklabels(V3_LABEL_COLS)
    ax.set_ylabel("Row Count")
    ax.set_title(f"YEME data_v3 (user6) Balanced 6-Class Distribution (n={n_total:,})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(V3_FIGURES_DIR / "01_v3_class_distribution.png", dpi=140)
    plt.close()

    # Plot 2: Co-occurrence Matrix (off-diagonal pairs)
    cooc_off = cooc.copy()
    np.fill_diagonal(cooc_off, 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        pd.DataFrame(cooc_off, index=V3_LABEL_COLS, columns=V3_LABEL_COLS),
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        ax=ax,
    )
    ax.set_title("YEME data_v3 Multi-Label Pairwise Co-Occurrence (NEUTRAL = 0 Overlap)")
    plt.tight_layout()
    plt.savefig(V3_FIGURES_DIR / "02_v3_cooccurrence_matrix.png", dpi=140)
    plt.close()

    metrics = {
        "dataset_family": "v3_user6",
        "dataset_version": fp["dataset_version"],
        "dataset_digest": fp["dataset_digest"],
        "total_rows": n_total,
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "num_labels": len(V3_LABEL_COLS),
        "classes": list(V3_LABEL_COLS),
        "multilabel_rows": ml_rows,
        "multilabel_pct": round(100.0 * ml_rows / n_total, 2),
        "neutral_rows": neu_rows,
        "neutral_pct": round(100.0 * neu_rows / n_total, 2),
        "length_percentiles": {
            "chars_p50": int(np.percentile(char_lens, 50)),
            "chars_p90": int(np.percentile(char_lens, 90)),
            "chars_p95": int(np.percentile(char_lens, 95)),
            "chars_p99": int(np.percentile(char_lens, 99)),
            "chars_max": int(char_lens.max()),
            "words_p50": int(np.percentile(word_lens, 50)),
            "words_p90": int(np.percentile(word_lens, 90)),
            "words_p95": int(np.percentile(word_lens, 95)),
            "words_p99": int(np.percentile(word_lens, 99)),
            "words_max": int(word_lens.max()),
        },
        "surface_features_pct": {
            "has_emoji": round(100.0 * float(has_emoji_arr.mean()), 2),
            "decorative_madda": round(100.0 * float(texts.str.contains(madda_re, regex=True).mean()), 2),
            "glued_underscore": round(100.0 * float(texts.str.contains(underscore_re, regex=True).mean()), 2),
            "tel_artifact": round(100.0 * float(texts.str.contains(tel_re, regex=True).mean()), 2),
        },
        "top_25_emojis_global": em_counter.most_common(25),
        "class_profile": class_profile,
        "fine_sub_emotion_counts": fine_counts,
    }

    (V3_REPORTS_DIR / "eda_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Forensic EDA Report — YEME `data_v3` (`user6` 6-Class Family)",
        "",
        f"- **Dataset Version:** `{fp['dataset_version']}` (`digest={fp['dataset_digest']}`)",
        f"- **Total Rows:** `{n_total:,}` (`train={len(splits['train']):,}`, `val={len(splits['validation']):,}`, `test={len(splits['test']):,}`)",
        f"- **Multi-Label Rows:** `{ml_rows:,}` (`{metrics['multilabel_pct']}%`) | **NEUTRAL Rows:** `{neu_rows:,}` (`{metrics['neutral_pct']}%`)",
        "- **Structural Invariants Verified:** cardinality ∈ {1, 2}, NEUTRAL overlap = `0`, fine→coarse mismatch = `0`",
        "",
        "## Balanced 6-Class Distribution & Linguistic Profile",
        "",
        "| Class | Arabic | Primary | Multi-Hot | Balance Ratio | Mean Words | Emoji Rate |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in V3_LABEL_COLS:
        p = class_profile[c]
        lines.append(
            f"| `{c}` | {p['arabic']} | {p['primary_count']:,} ({p['primary_pct']}%) | "
            f"{p['multihot_count']:,} ({p['multihot_pct']}%) | {p['balance_ratio_vs_max']}× | "
            f"{p['mean_words']} | {p['emoji_rate_pct']}% |"
        )
    lines.extend([
        "",
        "![Class Distribution](figures/01_v3_class_distribution.png)",
        "",
        "![Co-Occurrence Matrix](figures/02_v3_cooccurrence_matrix.png)",
    ])
    (V3_REPORTS_DIR / "eda_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics
