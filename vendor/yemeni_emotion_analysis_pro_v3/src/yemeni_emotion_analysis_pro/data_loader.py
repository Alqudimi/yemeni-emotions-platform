"""Fast, verified dataset loader for eng7mi/yeme-text-emotion-analysis."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DATA_RAW_DIR, LABEL2ID, LABEL_COLS, NEUTRAL_IDX


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_dataset_fingerprint(raw_dir: Path = DATA_RAW_DIR) -> dict[str, Any]:
    """Read live dataset version, build_digest, and split sizes from metadata/dataset_stats.json."""
    stats_path = raw_dir / "metadata" / "dataset_stats.json"
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        digest = str(stats.get("build_digest", "")).strip()
        total_rows = int(stats.get("total_rows", 0))
        sp = stats.get("splits", {})
        split_sizes = {
            "train": int(sp.get("train", {}).get("rows", 0)),
            "validation": int(sp.get("validation", {}).get("rows", 0)),
            "test": int(sp.get("test", {}).get("rows", 0)),
        }
        base_ver = str(stats.get("version", "v1.1")).strip()
        ver_tag = f"v1.1-{total_rows}-{digest}" if digest else f"{base_ver}-{total_rows}"
        return {
            "dataset_version": ver_tag,
            "dataset_digest": digest,
            "total_rows": total_rows,
            "split_sizes": split_sizes,
        }

    # Fallback: count rows directly from shards if metadata JSON is absent
    splits = load_splits(raw_dir)
    split_sizes = {k: int(len(v)) for k, v in splits.items()}
    total_rows = sum(split_sizes.values())
    return {
        "dataset_version": f"v1.1-{total_rows}-unknown",
        "dataset_digest": "",
        "total_rows": total_rows,
        "split_sizes": split_sizes,
    }


def verify_sha256(raw_dir: Path = DATA_RAW_DIR) -> dict[str, bool]:
    """Verify SHA-256 checksums of every downloaded shard against metadata/dataset_stats.json."""
    stats_path = raw_dir / "metadata" / "dataset_stats.json"
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    results: dict[str, bool] = {}
    for rel_path, meta in stats.get("files", {}).items():
        fpath = raw_dir / rel_path
        if not fpath.exists():
            results[rel_path] = False
            continue
        h = hashlib.sha256()
        with open(fpath, "rb") as bf:
            for chunk in iter(lambda: bf.read(1 << 20), b""):
                h.update(chunk)
        results[rel_path] = h.hexdigest() == meta["sha256"]
    return results


def load_splits(raw_dir: Path = DATA_RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load train, validation, and test splits into DataFrames with typed columns."""
    data_dir = raw_dir / "data"
    train_files = sorted(data_dir.glob("train-*.jsonl.gz"))
    val_file = data_dir / "validation.jsonl.gz"
    test_file = data_dir / "test.jsonl.gz"

    train_rows: list[dict[str, Any]] = []
    for tf in train_files:
        train_rows.extend(_read_jsonl_gz(tf))

    val_rows = _read_jsonl_gz(val_file)
    test_rows = _read_jsonl_gz(test_file)

    splits = {
        "train": pd.DataFrame(train_rows),
        "validation": pd.DataFrame(val_rows),
        "test": pd.DataFrame(test_rows),
    }

    for name, df in splits.items():
        df["primary_id"] = df["single_label"].map(LABEL2ID).astype(np.int64)
        for col in LABEL_COLS:
            df[col] = df[col].astype(np.int8)
        df["num_labels"] = df[LABEL_COLS].sum(axis=1).astype(np.int8)
        df["is_multilabel"] = (df["num_labels"] > 1).astype(np.int8)
        df["is_neutral"] = df["NEUTRAL"].astype(np.int8)
        # Validate structural invariants
        assert df["primary_id"].isna().sum() == 0, f"Invalid single_label in {name}"
        assert (df["num_labels"] >= 1).all() and (df["num_labels"] <= 2).all(), f"Invalid label count in {name}"
        neutral_violation = ((df["NEUTRAL"] == 1) & (df["num_labels"] > 1)).sum()
        assert neutral_violation == 0, f"NEUTRAL combined with emotion in {name}: {neutral_violation}"

    return splits


def extract_targets(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (primary_ids [N], multi_hot [N, 13] float32)."""
    primary = df["primary_id"].to_numpy(dtype=np.int64)
    multi = df[LABEL_COLS].to_numpy(dtype=np.float32)
    return primary, multi
