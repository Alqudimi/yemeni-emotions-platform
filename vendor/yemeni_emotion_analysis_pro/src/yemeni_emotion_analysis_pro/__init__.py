"""Yemeni Arabic Text Emotion Analysis Pro.

State-of-the-art dual-head Yemeni dialect multi-label & primary emotion classification.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from .config import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    AUTHOR_USERNAME,
    ID2LABEL,
    LABEL2ID,
    LABEL_ARABIC,
    LABEL_COLS,
    NUM_LABELS,
)
from .inference import YemeniEmotionPredictor


def main() -> None:
    print(f"Yemeni Arabic Emotion Analysis Pro — by {AUTHOR_NAME} ({AUTHOR_USERNAME} <{AUTHOR_EMAIL}>)")
    print(f"13 Canonical Classes: {', '.join(LABEL_COLS)}")


__all__ = [
    "AUTHOR_NAME",
    "AUTHOR_USERNAME",
    "AUTHOR_EMAIL",
    "LABEL_COLS",
    "LABEL2ID",
    "ID2LABEL",
    "LABEL_ARABIC",
    "NUM_LABELS",
    "YemeniEmotionPredictor",
    "main",
]
