"""Misar-Inspired Adaptive Dialect-Preserving Preprocessing for Yemeni Arabic Emotion Analysis.

Empirically engineered from deep forensic analysis of YEME v1.1 (173,462 deduplicated Yemeni texts):
1. Preserves Yemeni dialect orthography & emojis (~69% emoji rate; never strip emojis).
2. Fixes decorative mid-word Alef-Madda (6.65% of corpus: e.g., حبنآ -> حبنا, لآ -> لا, آلمسنين -> المسنين)
   while protecting genuine MSA words (الآن, قرآن, مرآة, آمين, آسف, براءة, مفاجآت).
3. Fixes Yemeni mobile-keyboard Alef-Maksura typos (علئ -> على, الئ -> إلى, حتئ -> حتى, متئ -> متى).
4. Splits glued underscores (10.12% of corpus: راقت_لي -> راقت لي) and strips glued decorative markdown (*, ~).
5. Strips Telegram forwarding tags (|TEL:, TEL:) and invisible Unicode/bidi characters.
6. Isolates high-signal punctuation bursts (؟!, !؟, !!, ؟؟ — 9.32% in `surprise`, 3x-13x enriched!).
7. Tokenizer-Adaptive Emoji Preservation (`MisarTokenizerAdapter`): inspects the exact target
   backbone vocabulary and maps ONLY `[UNK]` emojis to native in-vocab equivalents / concise Arabic
   affective cues so zero emotional signal is lost to `[UNK]`.
8. Extracts 32 text-only Yemeni pragmatic, dialectal, punctuation & affective features for meta-stacking
   (strictly zero ID / provenance leakage).

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import re
from typing import Any

import emoji
import numpy as np
import pandas as pd

INVISIBLE_RE = re.compile(r"[\u200B\u200C\u200D\u200E\u200F\uFEFF\uFE0F]")
DIACRITICS_TATWEEL_RE = re.compile(r"[\u0640\u064B-\u065F\u0670]")
TEL_ARTIFACT_RE = re.compile(r"\|?\s*TEL\s*:", re.IGNORECASE)
GLUED_UNDERSCORE_RE = re.compile(r"([\u0621-\u064A0-9])_+([\u0621-\u064A0-9])")
GLUED_MARKDOWN_RE = re.compile(r"(?<=[\u0621-\u064A])[\*~]+|[\*~]+(?=[\u0621-\u064A])")
NON_LAUGH_ELONG_RE = re.compile(r"([^ه\d\s\.\!\؟\?])\1{2,}")
LAUGH_ELONG_RE = re.compile(r"ه{4,}")
MULTI_EX_RE = re.compile(r"!{3,}")
MULTI_Q_RE = re.compile(r"[؟\?]{3,}")
SURPRISE_PUNCT_ISO_RE = re.compile(r"([؟\?]+!+|!+[؟\?]+|[؟\?]{2}|!{2})")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
SPACE_AROUND_NL_RE = re.compile(r" *\n *")

# Decorative mid-word & definite-article Alef-Madda patterns
# Preserves genuine MSA words with real madda via negative lookbehind/check
MSA_MADDA_PROTECT = {
    "الآن", "الان", "قرآن", "القرآن", "قرآني", "قرآنية", "مرآة", "مفاجآت",
    "براءة", "قراءة", "إجراءات", "اجراءات", "مكافآت", "منشآت", "آمين", "آسف",
    "آسفة", "آه", "آخ", "آيات", "الآيات", "آثار", "الآثار", "آمال", "آلام",
    "الآلام", "آخرة", "الآخرة", "آدم", "آله", "آراء", "الآراء", "آلاف",
}
DECORATIVE_MADDA_WORD_RE = re.compile(r"[\u0621-\u064A]*آ[\u0621-\u064A]*")

# Common Yemeni keyboard Alef-Maksura typos (ئ instead of ى)
YEMENI_TYPO_MAP: dict[str, str] = {
    "علئ": "على",
    "الئ": "إلى",
    "إلئ": "إلى",
    "حتئ": "حتى",
    "متئ": "متى",
    "لدئ": "لدى",
    "احلئ": "أحلى",
    "أحلئ": "أحلى",
    "اغلئ": "أغلى",
    "أغلئ": "أغلى",
    "سلوئ": "سلوى",
    "تمنئ": "تمنى",
    "أتمنئ": "أتمنى",
    "اتمنئ": "أتمنى",
    "مستوئ": "مستوى",
    "ذكرئ": "ذكرى",
    "معنئ": "معنى",
    "انثئ": "أنثى",
    "مرضئ": "مرضى",
    "موتئ": "موتى",
    "شكوئ": "شكوى",
    "دعوئ": "دعوى",
    "اخرئ": "أخرى",
    "أخرئ": "أخرى",
    "ولئ": "ولى",
    "صلئ": "صلى",
    "يرضئ": "يرضى",
    "يبقئ": "يبقى",
    "ينسئ": "ينسى",
    "يرئ": "يرى",
    "جرئ": "جرى",
    "بكئ": "بكى",
}
YEMENI_TYPO_RE = re.compile(
    r"(?<![\u0621-\u064A])(" + "|".join(re.escape(k) for k in YEMENI_TYPO_MAP) + r")(?![\u0621-\u064A])"
)

ARABIC_INDIC_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# Rich semantic emoji fallback dictionary (used ONLY when an emoji would become [UNK] in a tokenizer!)
EMOJI_SEMANTIC_FALLBACK: dict[str, tuple[str, str]] = {
    # (close_native_emoji, arabic_cue)
    "🩵": ("💙", "قلب"),
    "🩷": ("💗", "قلب"),
    "🩶": ("❤", "قلب"),
    "🤍": ("❤", "قلب أبيض"),
    "🖤": ("💔", "قلب أسود"),
    "🤎": ("❤", "قلب"),
    "🥹": ("😢", "دموع تأثر"),
    "🥺": ("😢", "توسل وحزن"),
    "🫠": ("🙃", "إحراج"),
    "🫡": ("👍", "تحية"),
    "🫶": ("❤", "حب"),
    "🫣": ("🙈", "خجل"),
    "🫢": ("😳", "دهشة"),
    "🫤": ("😕", "استغراب"),
    "🫥": ("😶", "صمت"),
    "🥳": ("🎉", "احتفال وفرح"),
    "🥰": ("😍", "حب"),
    "🤩": ("😍", "إعجاب"),
    "🤯": ("😱", "صدمة ودهشة"),
    "🤬": ("😡", "غضب شديد"),
    "🤮": ("😒", "اشمئزاز"),
    "🤢": ("😒", "قرف"),
    "🤡": ("😂", "سخرية"),
    "💀": ("😂", "ضحك شديد"),
    "☠": ("😂", "سخرية"),
    "🥀": ("💔", "وردة ذابلة وحزن"),
    "🦋": ("🌸", "فراشة"),
    "🤲": ("🙏", "دعاء"),
    "🫂": ("❤", "عناق"),
    "🫰": ("❤", "حب"),
    "🤦": ("😒", "استياء"),
    "🤷": ("😕", "استغراب"),
    "🤣": ("😂", "ضحك"),
    "🤪": ("😜", "مزاح"),
    "🧐": ("🤔", "تساؤل"),
    "🤨": ("😕", "استغراب"),
    "🥱": ("😴", "ملل"),
    "🤭": ("😂", "ضحك"),
    "🤫": ("😶", "سكوت"),
    "😬": ("😰", "توتر وقلق"),
    "🤧": ("😢", "تعب"),
    "🤕": ("😢", "ألم"),
    "🤒": ("😢", "مرض"),
    "🥶": ("😰", "برد وخوف"),
    "🥵": ("😤", "حر وضيق"),
    "😈": ("😏", "مكر"),
    "💔": ("💔", "قلب مكسور"),
    "😂": ("😂", "ضحك"),
    "😹": ("😂", "ضحك"),
    "😳": ("😳", "دهشة"),
    "😱": ("😱", "صدمة وخوف"),
    "😰": ("😰", "قلق وخوف"),
    "😨": ("😨", "خوف"),
    "😡": ("😡", "غضب"),
    "😤": ("😤", "غضب"),
    "😒": ("😒", "استياء"),
    "😢": ("😢", "حزن"),
    "😭": ("😭", "بكاء وحزن"),
    "😔": ("😔", "حزن"),
    "😍": ("😍", "إعجاب وحب"),
    "❤": ("❤", "حب"),
    "🌚": ("🌚", "سخرية"),
    "🏆": ("🏆", "فوز"),
}

# Always-safe Unicode 15 rare emoji normalization for base cleaning
BASE_RARE_EMOJI_FALLBACK: dict[str, str] = {
    "🩵": "💙",
    "🩷": "💗",
    "🩶": "🤍",
    "🥹": "😢",
    "🫠": "🙃",
    "🫡": "👍",
    "🫶": "❤",
    "🫣": "🙈",
    "🫢": "😮",
    "🫤": "😕",
    "🫥": "😶",
}
BASE_RARE_EMOJI_TRANS = str.maketrans(BASE_RARE_EMOJI_FALLBACK)

EMOJI_ISO_RE = re.compile(
    r"([\U0001F1E0-\U0001F1FF\U0001F300-\U0001F9FF\U0001FA00-\U0001FAFF\u2600-\u27BF])"
)

# Pragmatic regexes for engineered features
LAUGH_DETECT_RE = re.compile(r"ه{3,}|هههه|ككك|خ{3,}")
SURPRISE_PUNCT_RE = re.compile(r"[؟\?]!|![؟\?]")
YEMENI_DIALECT_RE = re.compile(
    r"\b(شتي|ماشتي|ذحين|دحين|سع|عسب|حقي|حقه|حقي|ضبح|ضبحان|مليح|ياخي|ايش|ليش|فين|عشان|باي|ماشي|قده|قدو|بسير|سير|عاده|عادو|برضه|برضو|والله|صدج|قهد|زبط|طز|ياوه|ابسر|شوف)\b"
)
SURPRISE_WORDS_RE = re.compile(r"معقول|معقولة|صدق|صدج|مفاجأ|يا\s*ربا+ه|تخيلوا|معقوول|والله\s*جد|مش\s*مصدق|مستحيل|اي\s*حين")
FEAR_WORDS_RE = re.compile(r"خايف|خوف|خوفي|أخاف|اخاف|قلق|رعب|مرعب|انتبه|احذر|حذر|تحذير|الله\s*يستر|يا\s*ساتر|قصف|ضرب|خطر|مخيف")
ANGER_WORDS_RE = re.compile(r"نصاب|حرامي|كذاب|كلب|زفت|لعنة|يلعن|قهر|مقهور|حسبي\s*الله|تافه|حقير|وقح|زبالة|فساد|فاسد|ظلم|مظلوم")
LONGING_WORDS_RE = re.compile(r"اشتقت|شوق|مشتاق|حنين|يا\s*ليت|ليتني|اتمنى|أتمنى|نفسي\s*في|وحشتني|فقدتك|غايب|غيابك")
PRIDE_WORDS_RE = re.compile(r"يمني|اليمن|صنعاء|عدن|تعز|حضرموت|عزة\s*نفس|شهامة|مرجلة|كرامة|فخر|افتخر|أفتخر|أصيل|اصيل|هيبة|شامخ")
ADMIRATION_WORDS_RE = re.compile(r"راقت\s*لي|إبداع|ابداع|روعة|روعه|ما\s*شاء\s*الله|ماشاءالله|ونعم|جمال|جميل|مبدع|فخم|فخامة|ذوق")
CONDOLENCE_RE = re.compile(r"إنا\s*لله|انا\s*لله|رحمه\s*الله|الله\s*يرحم|عظم\s*الله|البقاء\s*لله|وفاة|توفي|مات|شهيد|استشهد")


def _normalize_decorative_madda(match: re.Match[str]) -> str:
    word = match.group(0)
    if word in MSA_MADDA_PROTECT:
        return word
    # Decorative 'آل...' prefix (e.g. آلمسنين, آلدنيا, آلحب) -> ال...
    if word.startswith("آل") and len(word) >= 4:
        word = "ال" + word[2:]
    # Decorative mid/end-word آ (e.g. حبنآ, لآ, أشيآء, معآك)
    if len(word) >= 2 and "آ" in word[1:]:
        word = word[0] + word[1:].replace("آ", "ا")
    return word


def clean_for_transformer(text: str, adaptive_emoji_map: dict[str, str] | None = None) -> str:
    """Misar-inspired adaptive cleaner preserving Yemeni dialect, emojis, and affective punctuation."""
    if not isinstance(text, str):
        return ""
    text = INVISIBLE_RE.sub("", text)
    text = DIACRITICS_TATWEEL_RE.sub("", text)
    text = TEL_ARTIFACT_RE.sub(" ", text)
    text = text.translate(ARABIC_INDIC_TO_ASCII)
    # Fix decorative mid-word Alef-Madda & Yemeni keyboard Alef-Maksura typos
    if "آ" in text:
        text = DECORATIVE_MADDA_WORD_RE.sub(_normalize_decorative_madda, text)
    if "ئ" in text:
        text = YEMENI_TYPO_RE.sub(lambda m: YEMENI_TYPO_MAP[m.group(0)], text)
    # Split glued underscores & strip glued markdown stars/tildes
    if "_" in text:
        text = GLUED_UNDERSCORE_RE.sub(r"\1 \2", text)
    if "*" in text or "~" in text:
        text = GLUED_MARKDOWN_RE.sub(" ", text)
    # Normalize linebreaks & elongations (keep 2x emphasis & ههه laughter)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = MULTI_NEWLINE_RE.sub("\n\n", text)
    text = NON_LAUGH_ELONG_RE.sub(r"\1\1", text)
    text = LAUGH_ELONG_RE.sub("ههه", text)
    text = MULTI_EX_RE.sub("!!", text)
    text = MULTI_Q_RE.sub("؟؟", text)
    # Isolate high-signal punctuation bursts (؟!, !؟, !!, ؟؟)
    text = SURPRISE_PUNCT_ISO_RE.sub(r" \1 ", text)
    # Apply tokenizer-adaptive emoji map if provided, else safe base fallback
    if adaptive_emoji_map:
        for src_em, dst_txt in adaptive_emoji_map.items():
            if src_em in text:
                text = text.replace(src_em, f" {dst_txt} ")
    else:
        text = text.translate(BASE_RARE_EMOJI_TRANS)
    # Space-isolate all remaining emojis so WordPiece never corrupts adjacent Arabic tokens
    text = EMOJI_ISO_RE.sub(r" \1 ", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    text = SPACE_AROUND_NL_RE.sub("\n", text)
    return text.strip()


class MisarTokenizerAdapter:
    """Automatically inspects a HuggingFace tokenizer and builds a zero-UNK emoji mapping.

    - If the tokenizer natively encodes an emoji (no [UNK]), keeps the native emoji untouched!
    - If the emoji produces [UNK], maps it to its closest IN-VOCAB native emoji (if supported),
      or to its concise Arabic semantic emotion cue (if the tokenizer lacks emoji tokens, e.g., QARiB).
    """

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
        for em, (fallback_em, ar_cue) in EMOJI_SEMANTIC_FALLBACK.items():
            if self._is_native(em):
                self.stats["native_kept"] += 1
                continue
            if fallback_em != em and self._is_native(fallback_em):
                self.emoji_map[em] = fallback_em
                self.stats["mapped_to_emoji"] += 1
            else:
                self.emoji_map[em] = f"[{ar_cue}]"
                self.stats["mapped_to_arabic"] += 1

    def clean(self, text: str) -> str:
        return clean_for_transformer(text, adaptive_emoji_map=self.emoji_map)

    def clean_batch(self, texts: list[str]) -> list[str]:
        em_map = self.emoji_map
        return [clean_for_transformer(t, adaptive_emoji_map=em_map) for t in texts]


def clean_for_lexical(text: str) -> str:
    """Normalized Yemeni Arabic cleaning specifically for TF-IDF / linear / GBDT lexical models."""
    text = clean_for_transformer(text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"ة", "ه", text)
    return text


def extract_engineered_features(texts: pd.Series) -> np.ndarray:
    """Extract 32 compact, text-only Yemeni pragmatic, dialectal, punctuation & emoji features.

    Strictly computed from `original_text` (zero ID/provenance leakage).
    """
    n = len(texts)
    feats = np.zeros((n, 32), dtype=np.float32)

    laugh_set = {"😂", "🤣", "😹", "😁", "😆", "💀"}
    heart_set = {"❤", "❤️", "🤍", "💙", "💜", "💗", "😍", "🥰", "😘", "🩵", "💕", "🫶"}
    sad_set = {"💔", "😢", "😭", "☹", "☹️", "😔", "😞", "🥀", "🥺", "🥹"}
    sarc_set = {"🌚", "🌝", "🙂", "🐸", "😏", "💦", "🤡"}
    surp_set = {"😳", "😱", "🤯", "😮", "😯", "🫢", "😲"}
    fear_set = {"😰", "😨", "😱", "🥺", "😖", "😬", "🥶"}
    joy_set = {"🥳", "🎉", "👏", "🎊", "🏆", "🥇", "🥈", "🥉", "✨"}
    anger_set = {"😡", "🤬", "😤", "😒", "🤦", "👎"}
    admire_set = {"😍", "😻", "🤩", "👏", "👌", "✨", "🌸", "👍"}

    for i, raw in enumerate(texts.tolist()):
        t = raw if isinstance(raw, str) else ""
        clen = len(t)
        words = t.split()
        wlen = len(words)
        lines = t.count("\n") + 1
        ems = [e["emoji"] for e in emoji.emoji_list(t)]
        n_em = len(ems)

        n_laugh_em = sum(1 for e in ems if e in laugh_set)
        n_heart_em = sum(1 for e in ems if e in heart_set)
        n_sad_em = sum(1 for e in ems if e in sad_set)
        n_sarc_em = sum(1 for e in ems if e in sarc_set)
        n_surp_em = sum(1 for e in ems if e in surp_set)
        n_fear_em = sum(1 for e in ems if e in fear_set)
        n_joy_em = sum(1 for e in ems if e in joy_set)
        n_anger_em = sum(1 for e in ems if e in anger_set)
        n_admire_em = sum(1 for e in ems if e in admire_set)

        n_q = t.count("؟") + t.count("?")
        n_ex = t.count("!")
        has_surp_punct = 1.0 if SURPRISE_PUNCT_RE.search(t) else 0.0
        has_laugh = 1.0 if LAUGH_DETECT_RE.search(t) else 0.0
        has_dua = 1.0 if ("اللهم" in t or "يارب" in t or "يا رب" in t) else 0.0
        has_hamd = 1.0 if ("الحمدلله" in t or "الحمد لله" in t or "شكرا" in t or "شكراً" in t) else 0.0
        has_bot_poll = 1.0 if ("لو خيروك" in t or "همسة" in t or "🏆" in t or "تمينا" in t or "فقرة" in t) else 0.0
        has_colon_header = 1.0 if (":" in t[:40] and lines >= 2) else 0.0

        yem_hits = len(YEMENI_DIALECT_RE.findall(t))
        has_surp_w = 1.0 if SURPRISE_WORDS_RE.search(t) else 0.0
        has_fear_w = 1.0 if FEAR_WORDS_RE.search(t) else 0.0
        has_anger_w = 1.0 if ANGER_WORDS_RE.search(t) else 0.0
        has_long_w = 1.0 if LONGING_WORDS_RE.search(t) else 0.0
        has_pride_w = 1.0 if PRIDE_WORDS_RE.search(t) else 0.0
        has_adm_w = 1.0 if ADMIRATION_WORDS_RE.search(t) else 0.0
        has_cond_w = 1.0 if CONDOLENCE_RE.search(t) else 0.0
        has_digits = 1.0 if any(ch.isdigit() for ch in t) else 0.0
        excl_ratio = n_ex / max(wlen, 1)
        quest_ratio = n_q / max(wlen, 1)

        feats[i] = [
            np.log1p(clen),
            np.log1p(wlen),
            np.log1p(lines),
            np.log1p(n_em),
            n_em / max(wlen, 1),
            np.log1p(n_laugh_em),
            np.log1p(n_heart_em),
            np.log1p(n_sad_em),
            np.log1p(n_sarc_em),
            min(n_q, 5),
            min(n_ex, 5),
            has_laugh,
            has_dua,
            has_hamd,
            has_bot_poll,
            has_colon_header,
            # New 16 v2.0 Yemeni affective & pragmatic features
            has_surp_punct,
            np.log1p(n_surp_em),
            np.log1p(n_fear_em),
            np.log1p(n_joy_em),
            np.log1p(n_anger_em),
            np.log1p(n_admire_em),
            np.log1p(yem_hits),
            has_surp_w,
            has_fear_w,
            has_anger_w,
            has_long_w,
            has_pride_w,
            has_adm_w,
            has_cond_w,
            excl_ratio,
            quest_ratio + 0.1 * has_digits,
        ]
    return feats
