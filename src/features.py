"""Fast, language-agnostic stylometric and LLM-formatting feature extractor (inference-only)."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

WORD_RE = re.compile(r"\w+", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"[.!?…]+(?:\s+|$)")
PARA_SPLIT_RE = re.compile(r"\n\s*\n")
BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
LATIN_RE = re.compile(r"[A-Za-z]")
DOUBLE_STAR_RE = re.compile(r"\*\*")

FEATURE_NAMES: list[str] = [
    # Length & structure (13)
    "char_len",
    "word_count",
    "sent_count",
    "line_count",
    "para_count",
    "avg_word_len",
    "std_word_len",
    "avg_sent_len_words",
    "std_sent_len_words",
    "cv_sent_len",
    "max_sent_len_words",
    "min_sent_len_words",
    "avg_para_len_chars",
    # Lexical richness (5)
    "ttr",
    "hapax_ratio",
    "bigram_unique_ratio",
    "long_word_ratio",
    "short_word_ratio",
    # Punctuation & LLM formatting markers (15)
    "comma_ratio",
    "period_ratio",
    "excl_ratio",
    "quest_ratio",
    "colon_ratio",
    "semicolon_ratio",
    "hyphen_ratio",
    "em_dash_ratio",
    "en_dash_ratio",
    "quote_ratio",
    "paren_ratio",
    "newline_ratio",
    "double_newline_ratio",
    "bullet_line_ratio",
    "markdown_marker_ratio",
    # Character classes & entropy (7)
    "upper_ratio",
    "digit_ratio",
    "space_ratio",
    "cyrillic_ratio",
    "latin_ratio",
    "all_caps_word_ratio",
    "char_entropy",
]


def _mean_std(values: list[int]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def extract_text_features(text: str) -> list[float]:
    """Extract 40 float stylometric & formatting features from a raw string."""
    if not text:
        return [0.0] * len(FEATURE_NAMES)

    char_len = len(text)
    inv_char = 1.0 / char_len

    # Words
    words = WORD_RE.findall(text)
    word_count = len(words)
    if word_count > 0:
        inv_word = 1.0 / word_count
        word_lens = [len(w) for w in words]
        avg_word_len, std_word_len = _mean_std(word_lens)
        long_word_ratio = sum(1 for wl in word_lens if wl >= 8) * inv_word
        short_word_ratio = sum(1 for wl in word_lens if wl <= 3) * inv_word

        lower_words = [w.lower() for w in words]
        word_freq = Counter(lower_words)
        ttr = len(word_freq) * inv_word
        hapax_ratio = sum(1 for c in word_freq.values() if c == 1) * inv_word

        if word_count > 1:
            n_bigrams = word_count - 1
            uniq_bigrams = len(
                {(lower_words[i], lower_words[i + 1]) for i in range(n_bigrams)}
            )
            bigram_unique_ratio = uniq_bigrams / n_bigrams
        else:
            bigram_unique_ratio = 0.0

        all_caps_word_ratio = (
            sum(1 for w in words if len(w) >= 2 and w.isupper()) * inv_word
        )
    else:
        avg_word_len = 0.0
        std_word_len = 0.0
        long_word_ratio = 0.0
        short_word_ratio = 0.0
        ttr = 0.0
        hapax_ratio = 0.0
        bigram_unique_ratio = 0.0
        all_caps_word_ratio = 0.0

    # Sentences & burstiness
    raw_sents = SENT_SPLIT_RE.split(text)
    sent_word_counts = [len(WORD_RE.findall(s)) for s in raw_sents]
    sent_word_counts = [c for c in sent_word_counts if c > 0]
    sent_count = len(sent_word_counts)
    if sent_count > 0:
        avg_sent_len, std_sent_len = _mean_std(sent_word_counts)
        cv_sent_len = std_sent_len / avg_sent_len if avg_sent_len > 0 else 0.0
        max_sent_len = float(max(sent_word_counts))
        min_sent_len = float(min(sent_word_counts))
    else:
        avg_sent_len = 0.0
        std_sent_len = 0.0
        cv_sent_len = 0.0
        max_sent_len = 0.0
        min_sent_len = 0.0

    # Lines & paragraphs
    lines = text.splitlines()
    line_count = len(lines) if lines else 1
    bullet_lines = sum(1 for ln in lines if BULLET_LINE_RE.match(ln))
    bullet_line_ratio = bullet_lines / line_count

    paras = [p for p in PARA_SPLIT_RE.split(text) if p.strip()]
    para_count = len(paras) if paras else 1
    avg_para_len_chars = sum(len(p) for p in paras) / para_count if paras else float(char_len)

    # Punctuation & LLM formatting markers
    comma_ratio = text.count(",") * inv_char
    period_ratio = text.count(".") * inv_char
    excl_ratio = text.count("!") * inv_char
    quest_ratio = text.count("?") * inv_char
    colon_ratio = text.count(":") * inv_char
    semicolon_ratio = text.count(";") * inv_char
    hyphen_ratio = text.count("-") * inv_char
    em_dash_ratio = text.count("—") * inv_char
    en_dash_ratio = text.count("–") * inv_char
    quote_ratio = (
        text.count('"') + text.count("'") + text.count("«") + text.count("»")
    ) * inv_char
    paren_ratio = (text.count("(") + text.count(")")) * inv_char
    newline_ratio = text.count("\n") * inv_char
    double_newline_ratio = text.count("\n\n") * inv_char
    markdown_marker_ratio = (
        len(DOUBLE_STAR_RE.findall(text)) + text.count("#") + text.count("`")
    ) * inv_char

    # Character classes & entropy
    char_counts = Counter(text)
    upper_count = 0
    digit_count = 0
    space_count = 0
    entropy = 0.0
    for ch, cnt in char_counts.items():
        if ch.isupper():
            upper_count += cnt
        elif ch.isdigit():
            digit_count += cnt
        elif ch.isspace():
            space_count += cnt
        p = cnt * inv_char
        entropy -= p * math.log2(p)

    cyrillic_ratio = len(CYRILLIC_RE.findall(text)) * inv_char
    latin_ratio = len(LATIN_RE.findall(text)) * inv_char

    return [
        float(char_len),
        float(word_count),
        float(sent_count),
        float(line_count),
        float(para_count),
        avg_word_len,
        std_word_len,
        avg_sent_len,
        std_sent_len,
        cv_sent_len,
        max_sent_len,
        min_sent_len,
        avg_para_len_chars,
        ttr,
        hapax_ratio,
        bigram_unique_ratio,
        long_word_ratio,
        short_word_ratio,
        comma_ratio,
        period_ratio,
        excl_ratio,
        quest_ratio,
        colon_ratio,
        semicolon_ratio,
        hyphen_ratio,
        em_dash_ratio,
        en_dash_ratio,
        quote_ratio,
        paren_ratio,
        newline_ratio,
        double_newline_ratio,
        bullet_line_ratio,
        markdown_marker_ratio,
        upper_count * inv_char,
        digit_count * inv_char,
        space_count * inv_char,
        cyrillic_ratio,
        latin_ratio,
        all_caps_word_ratio,
        entropy,
    ]


def _extract_batch(texts: list[str]) -> np.ndarray:
    arr = np.empty((len(texts), len(FEATURE_NAMES)), dtype=np.float32)
    for i, t in enumerate(texts):
        arr[i] = extract_text_features(t)
    return arr


def extract_features_array(texts: list[str]) -> np.ndarray:
    """Extract features for an in-memory list of strings (used at inference)."""
    return _extract_batch(texts)
