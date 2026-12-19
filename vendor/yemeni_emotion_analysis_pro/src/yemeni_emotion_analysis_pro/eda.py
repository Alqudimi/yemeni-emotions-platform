"""Deep forensic Exploratory Data Analysis (EDA) for Yemeni Arabic Emotion Analysis."""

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
    DATA_RAW_DIR,
    EMOTION_ONLY_COLS,
    FIGURES_DIR,
    LABEL_ARABIC,
    LABEL_COLS,
    REPORTS_DIR,
)
from .data_loader import get_dataset_fingerprint, load_splits, verify_sha256

URL_RE = re.compile(r"https?://\S+|www\.\S+|t\.me/\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#[\w\u0600-\u06FF]+")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL_RE = re.compile(r"\u0640")
ELONGATION_RE = re.compile(r"(.)\1{2,}")
LATIN_RE = re.compile(r"[A-Za-z]{2,}")
ARABIC_INDIC_DIGIT_RE = re.compile(r"[\u0660-\u0669]")
LAUGH_RE = re.compile(r"ه{3,}|هههه|ككك|خ{3,}")

YEMENI_MARKERS = [
    "اشتي", "مشتيش", "قدو", "قدني", "قدك", "ماشي", "مابش", "مابه", "بش", "ذي",
    "القات", "مخزن", "تخزينه", "يمن نت", "صنعاء", "عدن", "تعز", "حضرموت", "إب",
    "ياخي", "ياخوي", "والله", "قده", "عاده", "حالي", "مليح", "خارجني", "شله",
    "ابسر", "شوف", "ليش", "وين", "فين", "ايش", "وش", "كيه", "قلك", "مالك",
    "حقي", "حقك", "حقه", "طز", "هيا", "بالله", "يارب", "اللهم", "الحمدلله",
    "شكرا", "مشكور", "لو خيروك", "همسة",
]


def _normalize_for_dup_check(text: str) -> str:
    t = text.strip()
    t = re.sub(r"\s+", " ", t)
    t = DIACRITICS_RE.sub("", t)
    t = TATWEEL_RE.sub("", t)
    return t


def run_full_eda(
    raw_dir: Path = DATA_RAW_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute comprehensive EDA, save JSON metrics, Markdown report, and plots."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    ds_fp = get_dataset_fingerprint(raw_dir)
    sha_ok = verify_sha256(raw_dir)
    splits = load_splits(raw_dir)

    all_dfs = []
    for sname, sdf in splits.items():
        tmp = sdf.copy()
        tmp["split"] = sname
        all_dfs.append(tmp)
    full_df = pd.concat(all_dfs, ignore_index=True)

    # 1. Basic structural & integrity stats
    total_rows = len(full_df)
    null_counts = full_df.isna().sum().to_dict()
    empty_texts = int((full_df["original_text"].str.strip() == "").sum())
    id_min, id_max = int(full_df["id"].min()), int(full_df["id"].max())
    unique_ids = int(full_df["id"].nunique())

    # 2. Exact & normalized duplicate / leakage forensics
    full_df["norm_text"] = full_df["original_text"].map(_normalize_for_dup_check)

    dup_stats: dict[str, Any] = {}
    for col in ["original_text", "norm_text"]:
        unique_total = int(full_df[col].nunique())
        dup_rows_total = total_rows - unique_total
        train_set = set(full_df.loc[full_df["split"] == "train", col])
        val_set = set(full_df.loc[full_df["split"] == "validation", col])
        test_set = set(full_df.loc[full_df["split"] == "test", col])

        val_in_train = int(full_df.loc[full_df["split"] == "validation", col].isin(train_set).sum())
        test_in_train = int(full_df.loc[full_df["split"] == "test", col].isin(train_set).sum())
        test_in_val = int(full_df.loc[full_df["split"] == "test", col].isin(val_set).sum())

        # Label consistency across identical texts
        grp = full_df.groupby(col)["emotion_label"].nunique()
        dup_groups = grp[full_df.groupby(col).size() > 1]
        inconsistent_groups = int((dup_groups > 1).sum())

        dup_stats[col] = {
            "unique_texts": unique_total,
            "duplicate_rows": dup_rows_total,
            "duplicate_rate_pct": round(100.0 * dup_rows_total / total_rows, 4),
            "val_rows_in_train": val_in_train,
            "val_overlap_pct": round(100.0 * val_in_train / len(splits["validation"]), 4),
            "test_rows_in_train": test_in_train,
            "test_overlap_pct": round(100.0 * test_in_train / len(splits["test"]), 4),
            "test_rows_in_val": test_in_val,
            "duplicate_groups_count": int(len(dup_groups)),
            "label_inconsistent_dup_groups": inconsistent_groups,
        }

    # 3. Length & linguistic profile
    texts = full_df["original_text"]
    full_df["char_len"] = texts.str.len()
    full_df["word_len"] = texts.str.split().str.len()
    full_df["line_count"] = texts.str.count("\n") + 1
    full_df["has_url"] = texts.str.contains(URL_RE)
    full_df["has_mention"] = texts.str.contains(MENTION_RE)
    full_df["has_hashtag"] = texts.str.contains(HASHTAG_RE)
    full_df["has_diacritics"] = texts.str.contains(DIACRITICS_RE)
    full_df["has_tatweel"] = texts.str.contains(TATWEEL_RE)
    full_df["has_elongation"] = texts.str.contains(ELONGATION_RE)
    full_df["has_latin"] = texts.str.contains(LATIN_RE)
    full_df["has_arabic_indic_digits"] = texts.str.contains(ARABIC_INDIC_DIGIT_RE)
    full_df["has_laugh"] = texts.str.contains(LAUGH_RE)
    full_df["has_question"] = texts.str.contains(r"[؟?]")
    full_df["has_exclamation"] = texts.str.contains(r"!")

    # Emoji extraction (fast)
    emoji_counts_per_row = []
    class_emoji_counters: dict[str, Counter] = {c: Counter() for c in LABEL_COLS}
    global_emoji_counter: Counter = Counter()

    for txt, lbl in zip(full_df["original_text"].tolist(), full_df["single_label"].tolist()):
        ems = [e["emoji"] for e in emoji.emoji_list(txt)]
        emoji_counts_per_row.append(len(ems))
        if ems:
            global_emoji_counter.update(ems)
            class_emoji_counters[lbl].update(ems)

    full_df["emoji_count"] = emoji_counts_per_row
    full_df["has_emoji"] = full_df["emoji_count"] > 0

    length_percentiles = {
        "char_len": {
            f"p{p}": float(np.percentile(full_df["char_len"], p))
            for p in [0, 5, 25, 50, 75, 90, 95, 99, 99.5, 100]
        },
        "word_len": {
            f"p{p}": float(np.percentile(full_df["word_len"], p))
            for p in [0, 5, 25, 50, 75, 90, 95, 99, 99.5, 100]
        },
    }

    surface_features_pct = {
        feat: round(100.0 * float(full_df[feat].mean()), 3)
        for feat in [
            "has_emoji", "has_url", "has_mention", "has_hashtag",
            "has_diacritics", "has_tatweel", "has_elongation",
            "has_latin", "has_arabic_indic_digits", "has_laugh",
            "has_question", "has_exclamation",
        ]
    }

    # Feature distribution by class (e.g., emoji rate, avg words, laugh rate, URL rate)
    class_profile: dict[str, dict[str, Any]] = {}
    for c in LABEL_COLS:
        sub = full_df[full_df["single_label"] == c]
        multihot_count = int(full_df[c].sum())
        secondary_only = int(((full_df[c] == 1) & (full_df["single_label"] != c)).sum())
        class_profile[c] = {
            "arabic": LABEL_ARABIC[c],
            "primary_count": int(len(sub)),
            "primary_pct": round(100.0 * len(sub) / total_rows, 3),
            "multihot_count": multihot_count,
            "multihot_pct": round(100.0 * multihot_count / total_rows, 3),
            "secondary_only_count": secondary_only,
            "imbalance_ratio_vs_humor": round(int((full_df["single_label"] == "humor").sum()) / max(len(sub), 1), 2),
            "mean_chars": round(float(sub["char_len"].mean()), 1),
            "median_chars": round(float(sub["char_len"].median()), 1),
            "mean_words": round(float(sub["word_len"].mean()), 1),
            "emoji_rate_pct": round(100.0 * float(sub["has_emoji"].mean()), 2),
            "laugh_rate_pct": round(100.0 * float(sub["has_laugh"].mean()), 2),
            "url_rate_pct": round(100.0 * float(sub["has_url"].mean()), 2),
            "question_rate_pct": round(100.0 * float(sub["has_question"].mean()), 2),
            "top_emojis": class_emoji_counters[c].most_common(8),
        }

    # 4. Yemeni lexical marker frequency & dominant emotion association
    marker_stats: dict[str, dict[str, Any]] = {}
    for marker in YEMENI_MARKERS:
        mask = full_df["original_text"].str.contains(re.escape(marker), regex=True)
        cnt = int(mask.sum())
        if cnt > 0:
            top_cls = full_df.loc[mask, "single_label"].value_counts().head(3).to_dict()
            marker_stats[marker] = {
                "count": cnt,
                "pct": round(100.0 * cnt / total_rows, 3),
                "top_classes": {k: int(v) for k, v in top_cls.items()},
            }

    # 5. Co-occurrence & label-combination analysis
    combo_counts = full_df["emotion_label"].value_counts()
    multilabel_combos = full_df.loc[full_df["is_multilabel"] == 1, "emotion_label"].value_counts()

    cooc_matrix = np.zeros((len(EMOTION_ONLY_COLS), len(EMOTION_ONLY_COLS)), dtype=np.int64)
    mat_vals = full_df[EMOTION_ONLY_COLS].to_numpy(dtype=np.int64)
    cooc_matrix = mat_vals.T @ mat_vals

    # 6. Batch / ID drift analysis (10,000-row buckets; vectorized for pandas 3 compatibility)
    full_df["id_bucket"] = ((full_df["id"] - 1) // 10000) + 1
    full_df["_is_humor"] = (full_df["single_label"] == "humor").astype(np.float64)
    full_df["_is_neutral"] = (full_df["single_label"] == "NEUTRAL").astype(np.float64)
    bucket_humor = (full_df.groupby("id_bucket")["_is_humor"].mean() * 100.0).round(2).to_dict()
    bucket_neutral = (full_df.groupby("id_bucket")["_is_neutral"].mean() * 100.0).round(2).to_dict()
    bucket_multi = (full_df.groupby("id_bucket")["is_multilabel"].mean() * 100.0).round(2).to_dict()
    bucket_mean_chars = full_df.groupby("id_bucket")["char_len"].mean().round(1).to_dict()

    # Check if split stratification is uniform across ID buckets
    split_bucket_props = (
        pd.crosstab(full_df["id_bucket"], full_df["split"], normalize="index") * 100.0
    ).round(2).to_dict()

    # 7. Check gratitude & rare-class linguistic nuances + sample examples
    rare_samples: dict[str, list[dict[str, Any]]] = {}
    for c in ["surprise", "fear_anxiety", "gratitude", "anger", "humor", "NEUTRAL"]:
        sub = full_df[full_df["single_label"] == c].head(5)
        rare_samples[c] = [
            {
                "id": int(r["id"]),
                "emotion_label": r["emotion_label"],
                "text": r["original_text"][:220],
            }
            for _, r in sub.iterrows()
        ]

    # --- Generate high-resolution EDA figures ---
    sns.set_theme(style="whitegrid")

    # Fig 1: Class Distribution (Primary vs Multi-hot, log & linear)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    order = sorted(LABEL_COLS, key=lambda c: class_profile[c]["multihot_count"], reverse=True)
    prim_vals = [class_profile[c]["primary_count"] for c in order]
    mh_vals = [class_profile[c]["multihot_count"] for c in order]
    y_pos = np.arange(len(order))

    axes[0].barh(y_pos - 0.18, mh_vals, height=0.35, label="Multi-Hot Total", color="#2563EB")
    axes[0].barh(y_pos + 0.18, prim_vals, height=0.35, label="Primary (single_label)", color="#F59E0B")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(order)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Count (Linear Scale)")
    axes[0].set_title("Class Distribution (Linear)")
    axes[0].legend()

    axes[1].barh(y_pos - 0.18, mh_vals, height=0.35, label="Multi-Hot Total", color="#2563EB")
    axes[1].barh(y_pos + 0.18, prim_vals, height=0.35, label="Primary (single_label)", color="#F59E0B")
    axes[1].set_xscale("log")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(order)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Count (Log Scale)")
    axes[1].set_title("Class Distribution (Log Scale — Highlighting Rare Classes)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(figures_dir / "01_class_distribution.png", dpi=150)
    plt.close()

    # Fig 2: Emotion Co-occurrence Heatmap (off-diagonal normalized / log)
    cooc_off = cooc_matrix.copy()
    np.fill_diagonal(cooc_off, 0)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        pd.DataFrame(cooc_off, index=EMOTION_ONLY_COLS, columns=EMOTION_ONLY_COLS),
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        ax=ax,
    )
    ax.set_title("Pairwise Emotion Co-Occurrence Matrix (180K Gold Multi-Label Rows)")
    plt.tight_layout()
    plt.savefig(figures_dir / "02_emotion_cooccurrence.png", dpi=150)
    plt.close()

    # Fig 3: Text Length Distribution & Emoji Rate by Class
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    clipped_words = np.clip(full_df["word_len"], 0, 120)
    axes[0].hist(clipped_words, bins=60, color="#10B981", edgecolor="white", alpha=0.85)
    axes[0].axvline(np.percentile(full_df["word_len"], 95), color="red", linestyle="--", label=f"p95 = {int(np.percentile(full_df['word_len'], 95))} words")
    axes[0].axvline(np.percentile(full_df["word_len"], 99), color="purple", linestyle="--", label=f"p99 = {int(np.percentile(full_df['word_len'], 99))} words")
    axes[0].set_title("Word Length Distribution (clipped at 120 words)")
    axes[0].set_xlabel("Words per Text")
    axes[0].set_ylabel("Row Count")
    axes[0].legend()

    emoji_rates = [class_profile[c]["emoji_rate_pct"] for c in order]
    axes[1].barh(order, emoji_rates, color="#8B5CF6")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Rows Containing Emojis (%)")
    axes[1].set_title("Emoji Prevalence by Primary Class")
    plt.tight_layout()
    plt.savefig(figures_dir / "03_length_and_emoji_profile.png", dpi=150)
    plt.close()

    # Fig 4: Corpus Drift Across ID Buckets (1..18, 10k rows each)
    fig, ax = plt.subplots(figsize=(12, 5))
    buckets = sorted(bucket_humor.keys())
    ax.plot(buckets, [bucket_humor[b] for b in buckets], marker="o", label="Humor %")
    ax.plot(buckets, [bucket_neutral[b] for b in buckets], marker="s", label="NEUTRAL %")
    ax.plot(buckets, [bucket_multi[b] for b in buckets], marker="^", label="Multi-Label %")
    ax.set_xticks(buckets)
    ax.set_xlabel("ID Bucket (10K rows per bucket: 1..18)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Distribution Shift Across Corpus ID Buckets (Batches 01–21)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "04_corpus_id_drift.png", dpi=150)
    plt.close()

    metrics = {
        "dataset_version": ds_fp["dataset_version"],
        "dataset_digest": ds_fp["dataset_digest"],
        "sha256_all_valid": all(sha_ok.values()),
        "sha256_details": sha_ok,
        "total_rows": total_rows,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "id_range": [id_min, id_max],
        "unique_ids": unique_ids,
        "empty_texts": empty_texts,
        "null_counts": {k: int(v) for k, v in null_counts.items() if v > 0},
        "multilabel_rows": int(full_df["is_multilabel"].sum()),
        "multilabel_pct": round(100.0 * float(full_df["is_multilabel"].mean()), 3),
        "unique_label_combinations": int(len(combo_counts)),
        "top_20_label_combinations": {k: int(v) for k, v in combo_counts.head(20).items()},
        "top_15_multilabel_pairs": {k: int(v) for k, v in multilabel_combos.head(15).items()},
        "duplicate_and_leakage_forensics": dup_stats,
        "length_percentiles": length_percentiles,
        "surface_features_pct": surface_features_pct,
        "top_25_emojis_global": global_emoji_counter.most_common(25),
        "class_profile": class_profile,
        "yemeni_marker_stats": marker_stats,
        "id_bucket_drift": {
            "humor_pct": bucket_humor,
            "neutral_pct": bucket_neutral,
            "multilabel_pct": bucket_multi,
            "mean_chars": bucket_mean_chars,
        },
        "rare_class_samples": rare_samples,
    }

    with open(reports_dir / "eda_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics
