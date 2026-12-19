"""Configuration, taxonomy, hierarchical fine-to-coarse mapping, and isolated paths for YEME v3 (user6).

Dataset source: https://huggingface.co/datasets/eng7mi/yeme-text-emotion-analysis/tree/main/data_v3
Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

from pathlib import Path

AUTHOR_NAME = "Abdulaziz mohammed Alqudimi"
AUTHOR_USERNAME = "Alqudimi"
AUTHOR_EMAIL = "abodx1234freey@gmail.com"
HF_NAMESPACE = "eng7mi"

GITHUB_REPO = "Alqudimi/yemeni-emotion-analysis-pro"
HF_MODEL_REPO = "eng7mi/yemeni-emotion-analysis-pro"
HF_DATASET_REPO = "eng7mi/yeme-text-emotion-analysis"

# Strict v3 namespace isolation across local disk, GitHub, and HuggingFace Hub
V3_FAMILY = "v3_user6"
HF_V3_PREFIX = "v3_user6"
HF_V3_CHECKPOINTS_PREFIX = f"{HF_V3_PREFIX}/checkpoints"
HF_V3_ENSEMBLE_PREFIX = f"{HF_V3_PREFIX}/ensemble"
HF_V3_REPORTS_PREFIX = f"{HF_V3_PREFIX}/reports"
HF_V3_README_PATH = f"{HF_V3_PREFIX}/README.md"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw_v3"
V3_MODELS_DIR = PROJECT_ROOT / "models" / V3_FAMILY
V3_ENSEMBLE_LOCAL_DIR = V3_MODELS_DIR / "ensemble"

# GitHub-tracked isolated folders (never collides with root v1/v2 README.md, reports/, or .gitignore's checkpoints/)
V3_REPO_DIR = PROJECT_ROOT / V3_FAMILY
V3_REPORTS_DIR = V3_REPO_DIR / "reports"
V3_FIGURES_DIR = V3_REPORTS_DIR / "figures"
V3_MODEL_CARDS_DIR = V3_REPO_DIR / "model_cards"
V3_ENSEMBLE_REPO_DIR = V3_REPO_DIR / "ensemble"

# Enforced lower bound on training epochs for all v3 neural models & distilled student
MIN_EPOCHS_REQUIRED: int = 6

# Canonical 6 stance/emotion classes of data_v3 (user6 config)
V3_LABEL_COLS: list[str] = [
    "POSITIVE",
    "NEUTRAL",
    "AFFECTION",
    "ANGER",
    "SADNESS",
    "FEAR",
]

V3_EMOTION_ONLY_COLS: list[str] = [c for c in V3_LABEL_COLS if c != "NEUTRAL"]
V3_NEUTRAL_IDX: int = V3_LABEL_COLS.index("NEUTRAL")
V3_NUM_LABELS: int = len(V3_LABEL_COLS)

V3_LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(V3_LABEL_COLS)}
V3_ID2LABEL: dict[int, str] = {i: label for i, label in enumerate(V3_LABEL_COLS)}

V3_LABEL_ARABIC: dict[str, str] = {
    "POSITIVE": "إيجابي (فرح / أمل / فخر / إعجاب / امتنان)",
    "NEUTRAL": "محايد",
    "AFFECTION": "مودة ومحبة (حب / شوق)",
    "ANGER": "غضب واستياء",
    "SADNESS": "حزن وألم",
    "FEAR": "خوف وقلق",
}

V3_LABEL_ARABIC_SHORT: dict[str, str] = {
    "POSITIVE": "إيجابي",
    "NEUTRAL": "محايد",
    "AFFECTION": "مودة ومحبة",
    "ANGER": "غضب",
    "SADNESS": "حزن",
    "FEAR": "خوف وقلق",
}

# Canonical 11 fine-grained sub-emotion columns preserved inside data_v3 (humor & surprise excluded)
V3_FINE_COLS: list[str] = [
    "admiration",
    "gratitude",
    "hope_optimism",
    "joy",
    "pride",
    "NEUTRAL",
    "desire_longing",
    "love_affection",
    "anger",
    "sadness",
    "fear_anxiety",
]
V3_NUM_FINE_LABELS: int = len(V3_FINE_COLS)
V3_FINE2ID: dict[str, int] = {c: i for i, c in enumerate(V3_FINE_COLS)}

# Exact deterministic hierarchy: coarse class -> constituent fine-grained sub-emotion columns
V3_COARSE_TO_FINE_NAMES: dict[str, list[str]] = {
    "POSITIVE": ["admiration", "gratitude", "hope_optimism", "joy", "pride"],
    "NEUTRAL": ["NEUTRAL"],
    "AFFECTION": ["desire_longing", "love_affection"],
    "ANGER": ["anger"],
    "SADNESS": ["sadness"],
    "FEAR": ["fear_anxiety"],
}

V3_COARSE_TO_FINE_INDICES: list[list[int]] = [
    [V3_FINE2ID[f] for f in V3_COARSE_TO_FINE_NAMES[c]]
    for c in V3_LABEL_COLS
]
