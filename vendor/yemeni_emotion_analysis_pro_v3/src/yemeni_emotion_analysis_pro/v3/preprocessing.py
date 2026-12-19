"""Data-v3 Tailored Misar Adaptive Dialect Preprocessing & 36 Pragmatic Yemeni Meta-Features.

Empirically tuned from forensic audit of `eng7mi/yeme-text-emotion-analysis` (`data_v3`, 194,811 rows):
- Preserves Yemeni dialect orthography & emojis (zero UNK emoji loss across all backbones).
- Expands the tokenizer-adaptive emoji fallback dictionary with all Top-45 high-frequency
  data_v3 affective markers (e.g., ☻, 🍂, 🏆, ✨, 🌸, 😴, 🇾🇪, 😻, ☹, 🥇/🥈/🥉, etc.).
- Cleans truncated Telegram channel footers (`( TEL c`, `( TEL ٦`) without touching message content.
- Extracts 36 text-only Yemeni pragmatic, dialectal, affective & emoji features tailored to
  the 6 user6 stance classes (POSITIVE, NEUTRAL, AFFECTION, ANGER, SADNESS, FEAR).

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import re
from typing import Any

import emoji
import numpy as np
import pandas as pd

from ..preprocessing import (
    ADMIRATION_WORDS_RE,
    ANGER_WORDS_RE,
    ARABIC_INDIC_TO_ASCII,
    BASE_RARE_EMOJI_TRANS,
    CONDOLENCE_RE,
    DECORATIVE_MADDA_WORD_RE,
    DIACRITICS_TATWEEL_RE,
    EMOJI_ISO_RE,
    EMOJI_SEMANTIC_FALLBACK,
    FEAR_WORDS_RE,
    GLUED_MARKDOWN_RE,
    GLUED_UNDERSCORE_RE,
    INVISIBLE_RE,
    LAUGH_DETECT_RE,
    LAUGH_ELONG_RE,
    LONGING_WORDS_RE,
    MULTI_EX_RE,
    MULTI_NEWLINE_RE,
    MULTI_Q_RE,
    MULTI_SPACE_RE,
    NON_LAUGH_ELONG_RE,
    PRIDE_WORDS_RE,
    SPACE_AROUND_NL_RE,
    SURPRISE_PUNCT_ISO_RE,
    SURPRISE_PUNCT_RE,
    TEL_ARTIFACT_RE,
    YEMENI_DIALECT_RE,
    YEMENI_TYPO_MAP,
    YEMENI_TYPO_RE,
    _normalize_decorative_madda,
)

# Truncated Telegram channel watermarks audited in data_v3 (e.g., `\n( TEL c`, `\n( TEL ٦`)
V3_TEL_FOOTER_RE = re.compile(r"\n?\s*\(\s*TEL\b[^\n]*$", re.IGNORECASE)

# Additional high-signal lexical cues for the 6 user6 classes
V3_GRATITUDE_RE = re.compile(r"شكرا|شكراً|مشكور|يعطيك\s*العافيه|يعطيك\s*العافية|جزاك\s*الله|الحمد\s*لله|الحمدلله|تسلم|ممنون")
V3_HOPE_RE = re.compile(r"إن\s*شاء\s*الله|ان\s*شاء\s*الله|باذن\s*الله|بإذن\s*الله|يارب|يا\s*رب|اللهم|عوض|فرج|تفاؤل|متفائل|قريبا|سيأتي")
V3_AFFECTION_RE = re.compile(r"احبك|أحبك|حبيبي|حبيبتي|قلبي|عمري|روحي|حياتي|يا\s*غالي|غالي|عزيز|ود|مودة|عشق|اعشقك|أعشقك|فديتك|لبى")
V3_SAD_WORDS_RE = re.compile(r"حزن|حزين|ألم|الم|وجع|موجوع|بكاء|ابكي|أبكي|دموع|فراق|وداع|تعبان|مكسور|اكتئاب|ضيق|هموم|مقهور|خسارة|مؤلم")
V3_FEAR_CONFLICT_RE = re.compile(r"قصف|ضرب|غارة|غارات|انفجار|انفجارات|صاروخ|صواريخ|موت|الغفلة|عذاب|جهنم|زلزال|حرب|طيران|مخيف|رعب|احذروا")

# Expanded semantic emoji fallback dictionary covering ALL Top-45 data_v3 emojis
V3_EMOJI_SEMANTIC_FALLBACK: dict[str, tuple[str, str]] = {
    **EMOJI_SEMANTIC_FALLBACK,
    "☻": ("🌚", "سخرية"),
    "☺": ("😊", "ابتسامة"),
    "☹": ("😢", "حزن"),
    "✨": ("🌟", "تألق وإعجاب"),
    "🌟": ("✨", "نجمة"),
    "🌸": ("🌹", "وردة"),
    "🌹": ("🌸", "وردة وحب"),
    "🌷": ("🌸", "زهرة"),
    "🍃": ("🌸", "هدوء"),
    "🍂": ("💔", "خريف وحزن"),
    "💜": ("❤", "قلب بنفسجي"),
    "💙": ("❤", "قلب أزرق"),
    "💛": ("❤", "قلب أصفر"),
    "💚": ("❤", "قلب أخضر"),
    "💕": ("❤", "حب ومودة"),
    "💗": ("❤", "قلب حب"),
    "😻": ("😍", "إعجاب وحب"),
    "😴": ("😌", "راحة ونوم"),
    "🙂": ("😊", "ابتسامة خفيفة"),
    "🔥": ("👏", "حماس وفخامة"),
    "💭": ("🤔", "تأمل"),
    "❌": ("👎", "رفض"),
    "🏅": ("🏆", "جائزة"),
    "🥇": ("🏆", "مركز أول"),
    "🥈": ("🏆", "مركز ثاني"),
    "🥉": ("🏆", "مركز ثالث"),
    "🚶": ("😔", "رحيل"),
    "🎀": ("🌸", "زينة"),
    "👏": ("👍", "تصفيق وإعجاب"),
    "👌": ("👍", "ممتاز"),
    "🙈": ("😊", "خجل"),
    "💦": ("😅", "إحراج"),
    "😜": ("😂", "مزاح"),
    "😝": ("😂", "مزاح"),
    "🌱": ("🌸", "أمل"),
    "🇾": ("🇾", "اليمن"),
    "🇪": ("🇪", ""),
}


def clean_for_v3_transformer(text: str, adaptive_emoji_map: dict[str, str] | None = None) -> str:
    """Data-v3 tailored Misar cleaner preserving Yemeni dialect, emojis, and affective punctuation."""
    if not isinstance(text, str):
        return ""
    text = INVISIBLE_RE.sub("", text)
    text = DIACRITICS_TATWEEL_RE.sub("", text)
    text = V3_TEL_FOOTER_RE.sub("", text)
    text = TEL_ARTIFACT_RE.sub(" ", text)
    text = text.translate(ARABIC_INDIC_TO_ASCII)
    if "آ" in text:
        text = DECORATIVE_MADDA_WORD_RE.sub(_normalize_decorative_madda, text)
    if "ئ" in text:
        text = YEMENI_TYPO_RE.sub(lambda m: YEMENI_TYPO_MAP[m.group(0)], text)
    if "_" in text:
        text = GLUED_UNDERSCORE_RE.sub(r"\1 \2", text)
    if "*" in text or "~" in text:
        text = GLUED_MARKDOWN_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = MULTI_NEWLINE_RE.sub("\n\n", text)
    text = NON_LAUGH_ELONG_RE.sub(r"\1\1", text)
    text = LAUGH_ELONG_RE.sub("ههه", text)
    text = MULTI_EX_RE.sub("!!", text)
    text = MULTI_Q_RE.sub("؟؟", text)
    text = SURPRISE_PUNCT_ISO_RE.sub(r" \1 ", text)
    if adaptive_emoji_map:
        for src_em, dst_txt in adaptive_emoji_map.items():
            if src_em in text:
                rep = f" {dst_txt} " if dst_txt else " "
                text = text.replace(src_em, rep)
    else:
        text = text.translate(BASE_RARE_EMOJI_TRANS)
    text = EMOJI_ISO_RE.sub(r" \1 ", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    text = SPACE_AROUND_NL_RE.sub("\n", text)
    return text.strip()


class V3MisarTokenizerAdapter:
    """Inspects the exact target backbone tokenizer and maps ONLY [UNK] emojis for zero signal loss."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.unk_id = getattr(tokenizer, "unk_token_id", None)
        self.emoji_map: dict[str, str] = {}
        self.stats: dict[str, int] = {"native_kept": 0, "mapped_to_emoji": 0, "mapped_to_arabic": 0}
        self._build_map()

    def _is_native(self, token_str: str) -> bool:
        if not token_str:
            return False
        ids = self.tokenizer.encode(token_str, add_special_tokens=False)
        if not ids:
            return False
        if self.unk_id is not None and self.unk_id in ids:
            return False
        return True

    def _build_map(self) -> None:
        # Handle Yemeni flag pair first if regional indicators are UNK
        if not self._is_native("🇾🇪"):
            self.emoji_map["🇾🇪"] = "[علم اليمن]"
        for em, (fallback_em, ar_cue) in V3_EMOJI_SEMANTIC_FALLBACK.items():
            if em in ("🇾", "🇪"):
                continue
            if self._is_native(em):
                self.stats["native_kept"] += 1
                continue
            if fallback_em != em and self._is_native(fallback_em):
                self.emoji_map[em] = fallback_em
                self.stats["mapped_to_emoji"] += 1
            elif ar_cue:
                self.emoji_map[em] = f"[{ar_cue}]"
                self.stats["mapped_to_arabic"] += 1

    def clean(self, text: str) -> str:
        return clean_for_v3_transformer(text, adaptive_emoji_map=self.emoji_map)

    def clean_batch(self, texts: list[str]) -> list[str]:
        em_map = self.emoji_map
        return [clean_for_v3_transformer(t, adaptive_emoji_map=em_map) for t in texts]


def clean_for_v3_lexical(text: str) -> str:
    """Normalized Yemeni Arabic cleaning specifically for TF-IDF / linear lexical models on v3."""
    text = clean_for_v3_transformer(text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"ة", "ه", text)
    return text


def extract_v3_engineered_features(texts: pd.Series) -> np.ndarray:
    """Extract 36 text-only Yemeni pragmatic, dialectal, emoji & stance features for v3 meta-stacking.

    Strictly computed from `original_text` (zero ID / provenance leakage).
    """
    n = len(texts)
    feats = np.zeros((n, 36), dtype=np.float32)

    heart_set = {"❤", "❤️", "🤍", "💙", "💜", "💗", "😍", "🥰", "😘", "🩵", "💕", "🫶", "😻", "🌹", "💛", "💚", "🩷", "🤎"}
    sad_set = {"💔", "😢", "😭", "☹", "☹️", "😔", "😞", "🥀", "🥺", "🥹", "🍂", "🚶"}
    pos_set = {"🥳", "🎉", "👏", "🎊", "✨", "🌟", "👌", "👍", "🌸", "🌷", "🔥", "🤩", "😊", "☺", "🌱"}
    anger_set = {"😡", "🤬", "😤", "😒", "🤦", "👎", "❌"}
    fear_set = {"😰", "😨", "😱", "😖", "😬", "🥶"}
    neutral_bot_set = {"🏆", "🥇", "🥈", "🥉", "🏅", "💭", "🎀"}
    sarc_set = {"🌚", "🌝", "☻", "🙂", "🐸", "😏", "💦", "🤡", "😂", "🤣"}

    for i, raw in enumerate(texts.tolist()):
        t = raw if isinstance(raw, str) else ""
        clen = len(t)
        words = t.split()
        wlen = len(words)
        lines = t.count("\n") + 1
        ems = [e["emoji"] for e in emoji.emoji_list(t)]
        n_em = len(ems)
        has_black_smile = 1.0 if "☻" in t else 0.0

        n_heart_em = sum(1 for e in ems if e in heart_set)
        n_sad_em = sum(1 for e in ems if e in sad_set)
        n_pos_em = sum(1 for e in ems if e in pos_set)
        n_anger_em = sum(1 for e in ems if e in anger_set)
        n_fear_em = sum(1 for e in ems if e in fear_set)
        n_bot_em = sum(1 for e in ems if e in neutral_bot_set)
        n_sarc_em = sum(1 for e in ems if e in sarc_set) + has_black_smile

        n_q = t.count("؟") + t.count("?")
        n_ex = t.count("!")
        has_surp_punct = 1.0 if SURPRISE_PUNCT_RE.search(t) else 0.0
        has_laugh = 1.0 if LAUGH_DETECT_RE.search(t) else 0.0
        has_dua = 1.0 if ("اللهم" in t or "يارب" in t or "يا رب" in t) else 0.0
        has_grat = 1.0 if V3_GRATITUDE_RE.search(t) else 0.0
        has_hope = 1.0 if V3_HOPE_RE.search(t) else 0.0
        has_aff = 1.0 if V3_AFFECTION_RE.search(t) else 0.0
        has_sad_w = 1.0 if V3_SAD_WORDS_RE.search(t) else 0.0
        has_fear_conflict = 1.0 if V3_FEAR_CONFLICT_RE.search(t) else 0.0
        has_bot_poll = 1.0 if ("لو خيروك" in t or "همسة" in t or "🏆" in t or "تمينا" in t or "فقرة" in t) else 0.0
        has_colon_header = 1.0 if (":" in t[:40] and lines >= 2) else 0.0
        has_yemen_flag = 1.0 if ("🇾🇪" in t or "اليمن" in t or "يمني" in t) else 0.0

        yem_hits = len(YEMENI_DIALECT_RE.findall(t))
        has_fear_w = 1.0 if FEAR_WORDS_RE.search(t) else 0.0
        has_anger_w = 1.0 if ANGER_WORDS_RE.search(t) else 0.0
        has_long_w = 1.0 if LONGING_WORDS_RE.search(t) else 0.0
        has_pride_w = 1.0 if PRIDE_WORDS_RE.search(t) else 0.0
        has_adm_w = 1.0 if ADMIRATION_WORDS_RE.search(t) else 0.0
        has_cond_w = 1.0 if CONDOLENCE_RE.search(t) else 0.0
        has_digits = 1.0 if any(ch.isdigit() for ch in t) else 0.0
        has_quotes = 1.0 if ('"' in t or "«" in t or "{" in t) else 0.0
        excl_ratio = n_ex / max(wlen, 1)
        quest_ratio = n_q / max(wlen, 1)

        feats[i] = [
            np.log1p(clen),
            np.log1p(wlen),
            np.log1p(lines),
            np.log1p(n_em),
            n_em / max(wlen, 1),
            np.log1p(n_heart_em),
            np.log1p(n_sad_em),
            np.log1p(n_pos_em),
            np.log1p(n_anger_em),
            np.log1p(n_fear_em),
            np.log1p(n_bot_em),
            np.log1p(n_sarc_em),
            min(n_q, 5),
            min(n_ex, 5),
            has_surp_punct,
            has_laugh,
            has_dua,
            has_grat,
            has_hope,
            has_aff,
            has_sad_w,
            has_fear_conflict,
            has_bot_poll,
            has_colon_header,
            has_yemen_flag,
            np.log1p(yem_hits),
            has_fear_w,
            has_anger_w,
            has_long_w,
            has_pride_w,
            has_adm_w,
            has_cond_w,
            has_digits,
            has_quotes,
            excl_ratio,
            quest_ratio,
        ]
    return feats
