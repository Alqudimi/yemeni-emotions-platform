"""Yemeni Emotion Analysis Pro v3.1 (user6 / data_v3) — Isolated 6-Class SOTA Pipeline.

Strictly isolated from v1/v2 (13-class) models, reports, ensembles, and HuggingFace folders.
All v3 outputs are organized under `v3_user6/` in both GitHub and HuggingFace Hub.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from .config import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    AUTHOR_USERNAME,
    GITHUB_REPO,
    HF_DATASET_REPO,
    HF_MODEL_REPO,
    HF_V3_PREFIX,
    MIN_EPOCHS_REQUIRED,
    V3_FINE_COLS,
    V3_ID2LABEL,
    V3_LABEL2ID,
    V3_LABEL_ARABIC,
    V3_LABEL_COLS,
    V3_NEUTRAL_IDX,
    V3_NUM_FINE_LABELS,
    V3_NUM_LABELS,
)

__all__ = [
    "AUTHOR_NAME",
    "AUTHOR_USERNAME",
    "AUTHOR_EMAIL",
    "GITHUB_REPO",
    "HF_MODEL_REPO",
    "HF_DATASET_REPO",
    "HF_V3_PREFIX",
    "MIN_EPOCHS_REQUIRED",
    "V3_LABEL_COLS",
    "V3_LABEL2ID",
    "V3_ID2LABEL",
    "V3_LABEL_ARABIC",
    "V3_NEUTRAL_IDX",
    "V3_NUM_LABELS",
    "V3_FINE_COLS",
    "V3_NUM_FINE_LABELS",
]
