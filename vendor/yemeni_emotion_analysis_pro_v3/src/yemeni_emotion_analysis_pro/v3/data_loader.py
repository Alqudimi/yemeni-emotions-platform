"""Verified dataset loader for `eng7mi/yeme-text-emotion-analysis` (`data_v3` / `user6` 6-class family).

Reads:
- `data_v3/train-*.jsonl.gz` (175,349 rows)
- `data_v3/validation.jsonl.gz` (9,721 rows)
- `data_v3/test.jsonl.gz` (9,741 rows)
- `metadata_v3/dataset_stats.json` (version, build_digest, exact split counts)

Validates all structural invariants on every load:
- Zero missing `merged_primary` labels
- Exact label cardinality in {1, 2}
- Strict NEUTRAL mutual exclusivity (zero overlap with the 5 emotion classes)
- `merged_primary` is always active in the 6-class binary vector
- Exact consistency between the 11 fine-grained sub-emotion columns and the 6 merged classes

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    V3_COARSE_TO_FINE_NAMES,
    V3_DATA_RAW_DIR,
    V3_FINE_COLS,
    V3_LABEL2ID,
    V3_LABEL_COLS,
    V3_NUM_LABELS,
)


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_v3_dataset_fingerprint(raw_dir: Path = V3_DATA_RAW_DIR) -> dict[str, Any]:
    """Read live v3 dataset version, build_digest, classes, and split sizes from metadata_v3/dataset_stats.json."""
    stats_path = raw_dir / "metadata_v3" / "dataset_stats.json"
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
        base_ver = str(stats.get("version", "v3.1-gold-dedup-exact")).strip()
        ver_tag = f"{base_ver}-{total_rows}-{digest}" if digest else f"{base_ver}-{total_rows}"
        return {
            "dataset_family": "v3_user6",
            "dataset_version": ver_tag,
            "dataset_digest": digest,
            "num_labels": V3_NUM_LABELS,
            "classes": list(V3_LABEL_COLS),
            "total_rows": total_rows,
            "split_sizes": split_sizes,
        }

    splits = load_v3_splits(raw_dir)
    split_sizes = {k: int(len(v)) for k, v in splits.items()}
    total_rows = sum(split_sizes.values())
    return {
        "dataset_family": "v3_user6",
        "dataset_version": f"v3.1-user6-{total_rows}-unknown",
        "dataset_digest": "",
        "num_labels": V3_NUM_LABELS,
        "classes": list(V3_LABEL_COLS),
        "total_rows": total_rows,
        "split_sizes": split_sizes,
    }


def load_v3_splits(raw_dir: Path = V3_DATA_RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load data_v3 train, validation, and test splits into verified DataFrames."""
    data_dir = raw_dir / "data_v3"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Missing data_v3 directory at {data_dir}. Download `data_v3/**` & `metadata_v3/**` "
            f"from eng7mi/yeme-text-emotion-analysis and link {raw_dir}."
        )
    train_files = sorted(data_dir.glob("train-*.jsonl.gz"))
    val_file = data_dir / "validation.jsonl.gz"
    test_file = data_dir / "test.jsonl.gz"
    if not train_files or not val_file.exists() or not test_file.exists():
        raise FileNotFoundError(f"Incomplete data_v3 shards under {data_dir}")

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
        if "merged_primary" not in df.columns:
            raise ValueError(f"Missing 'merged_primary' column in data_v3 split '{name}'")
        df["primary_id"] = df["merged_primary"].map(V3_LABEL2ID)
        assert df["primary_id"].isna().sum() == 0, f"Invalid merged_primary values in {name}"
        df["primary_id"] = df["primary_id"].astype(np.int64)

        for col in V3_LABEL_COLS:
            df[col] = df[col].astype(np.int8)
        for fcol in V3_FINE_COLS:
            if fcol in df.columns:
                df[fcol] = df[fcol].astype(np.int8)

        df["num_labels"] = df[V3_LABEL_COLS].sum(axis=1).astype(np.int8)
        df["is_multilabel"] = (df["num_labels"] > 1).astype(np.int8)
        df["is_neutral"] = df["NEUTRAL"].astype(np.int8)

        # Structural invariant verification
        assert (df["num_labels"] >= 1).all() and (df["num_labels"] <= 2).all(), (
            f"Invalid label cardinality in data_v3/{name}: min={df['num_labels'].min()}, max={df['num_labels'].max()}"
        )
        neutral_violation = int(((df["NEUTRAL"] == 1) & (df["num_labels"] > 1)).sum())
        assert neutral_violation == 0, f"NEUTRAL combined with emotion in data_v3/{name}: {neutral_violation}"

        # Verify primary_id is always active in the 6-class binary targets
        bin_mat = df[V3_LABEL_COLS].to_numpy(dtype=np.int8)
        prim_active = bin_mat[np.arange(len(df)), df["primary_id"].to_numpy()]
        assert (prim_active == 1).all(), f"merged_primary not active in binary columns in data_v3/{name}"

        # Verify exact fine->coarse consistency whenever fine columns exist
        if all(fc in df.columns for fc in V3_FINE_COLS):
            for coarse_c, fine_list in V3_COARSE_TO_FINE_NAMES.items():
                expected = (df[fine_list].sum(axis=1) > 0).astype(np.int8)
                mismatch = int((df[coarse_c] != expected).sum())
                assert mismatch == 0, f"Fine->coarse mismatch for {coarse_c} in data_v3/{name}: {mismatch}"

    return splits


def extract_v3_targets(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (primary_ids [N] int64, multi_hot [N, 6] float32, fine_hot [N, 11] float32 or None)."""
    primary = df["primary_id"].to_numpy(dtype=np.int64)
    multi = df[V3_LABEL_COLS].to_numpy(dtype=np.float32)
    fine = (
        df[V3_FINE_COLS].to_numpy(dtype=np.float32)
        if all(fc in df.columns for fc in V3_FINE_COLS)
        else None
    )
    return primary, multi, fine
