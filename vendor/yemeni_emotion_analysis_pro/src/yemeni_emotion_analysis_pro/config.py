"""Project configuration, taxonomy definitions, and author metadata.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from pathlib import Path

AUTHOR_NAME = "Abdulaziz mohammed Alqudimi"
AUTHOR_USERNAME = "Alqudimi"
AUTHOR_EMAIL = "abodx1234freey@gmail.com"
HF_NAMESPACE = "eng7mi"

GITHUB_REPO = "Alqudimi/yemeni-emotion-analysis-pro"
HF_MODEL_REPO = "eng7mi/yemeni-emotion-analysis-pro"
HF_DATASET_REPO = "eng7mi/yeme-text-emotion-analysis"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Canonical 13 classes (12 emotions + strictly exclusive NEUTRAL)
LABEL_COLS: list[str] = [
    "humor",
    "desire_longing",
    "pride",
    "sadness",
    "anger",
    "love_affection",
    "gratitude",
    "admiration",
    "hope_optimism",
    "surprise",
    "fear_anxiety",
    "joy",
    "NEUTRAL",
]

EMOTION_ONLY_COLS: list[str] = [c for c in LABEL_COLS if c != "NEUTRAL"]
NEUTRAL_IDX: int = LABEL_COLS.index("NEUTRAL")
NUM_LABELS: int = len(LABEL_COLS)

LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABEL_COLS)}
ID2LABEL: dict[int, str] = {i: label for i, label in enumerate(LABEL_COLS)}

LABEL_ARABIC: dict[str, str] = {
    "humor": "فكاهة / سخرية",
    "desire_longing": "شوق / تمني",
    "pride": "فخر / اعتزاز",
    "sadness": "حزن / ألم",
    "anger": "غضب / استياء",
    "love_affection": "حب / مودة",
    "gratitude": "امتنان / شكر",
    "admiration": "إعجاب / تقدير",
    "hope_optimism": "أمل / تفاؤل",
    "surprise": "دهشة / مفاجأة",
    "fear_anxiety": "خوف / قلق",
    "joy": "فرح / سعادة",
    "NEUTRAL": "محايد",
}
