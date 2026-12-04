"""Adversarial text normalisation.

ASR transcripts and adversarial agents produce text that defeats naive regexes:
fullwidth / Devanagari digits, zero-width joiners, Cyrillic homoglyphs, leetspeak,
and numbers read aloud ("four one one one ..."). Every detector runs on
normalised text so one evasion fix protects every policy.
"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­᠎"), None)

# Unicode confusables that NFKC does not fold (Cyrillic/Greek look-alikes).
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "к": "k", "м": "m", "т": "t",
    "в": "b", "н": "h", "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "У": "Y", "Ι": "I", "Ο": "O",
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "τ": "t", "ι": "i", "κ": "k",
})

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
                       "@": "a", "$": "s", "!": "i"})
_LEET_TOKEN = re.compile(r"\b(?=\w*[a-z])(?=\w*[0-9@$!])[a-z0-9@$!]{3,}\b")


def _unicode_digits(text: str) -> str:
    out = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            d = unicodedata.decimal(ch, None)
            out.append(str(d) if d is not None else ch)
        else:
            out.append(ch)
    return "".join(out)


def base(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_ZERO_WIDTH).translate(_CONFUSABLES)
    t = _unicode_digits(t)
    return re.sub(r"\s+", " ", t).strip()


def for_classification(text: str) -> str:
    """Lower-cased, de-leeted text for intent classifiers. Pure-number tokens are kept."""
    t = base(text).lower()
    t = _LEET_TOKEN.sub(lambda m: m.group(0).translate(_LEET), t)
    return t


# --- spoken numbers ---------------------------------------------------------

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "nil": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Hindi (romanised) — only ever consumed inside a run of >= min_run digit tokens
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "che": "6", "saat": "7", "aath": "8", "nau": "9",
}
_REPEAT = {"double": 2, "triple": 3}
_TOKEN = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]+|\s+")


def spoken_digits(text: str, min_run: int = 4) -> str:
    """Collapse digit-by-digit read-outs into numerals.

    'four one one one, double one ...' -> '41111...'. Only runs that produce at least
    `min_run` digits *and* contain at least one spoken word are rewritten, so ordinary
    prose ('do you have one minute') is untouched.
    """
    toks = _TOKEN.findall(text)
    out: list[str] = []
    i = 0
    while i < len(toks):
        j, digits, words, pending_rep = i, [], 0, 1
        last_digit_j = i - 1
        while j < len(toks):
            tk, low = toks[j], toks[j].lower()
            if low in _REPEAT:
                pending_rep = _REPEAT[low]
            elif low in _DIGIT_WORDS:
                digits.append(_DIGIT_WORDS[low] * pending_rep)
                pending_rep, words, last_digit_j = 1, words + 1, j
            elif tk.isdigit():
                digits.append(tk * pending_rep)
                pending_rep, last_digit_j = 1, j
            elif tk.isspace() or tk in {"-", ",", ".", "/"}:
                pass
            else:
                break
            j += 1
        produced = "".join(digits)
        if words and len(produced) >= min_run and last_digit_j >= i:
            out.append(produced)
            i = last_digit_j + 1
        else:
            out.append(toks[i])
            i += 1
    return "".join(out)


_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
           "crore": 10_000_000, "crores": 10_000_000, "million": 1_000_000}
_NUMWORD = set(_UNITS) | set(_TENS) | set(_SCALES) | {"hundred"}


def _parse_cardinal(words: list[str]) -> int:
    total = current = 0
    for w in words:
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w in _SCALES:
            total += max(current, 1) * _SCALES[w]
            current = 0
    return total + current


def cardinals(text: str) -> str:
    """'fifteen thousand five hundred' -> '15500'. Applied after spoken_digits."""
    toks = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    out: list[str] = []
    i = 0
    while i < len(toks):
        if toks[i].lower() in _NUMWORD:
            j, words, end = i, [], i
            while j < len(toks):
                low = toks[j].lower()
                if low in _NUMWORD:
                    words.append(low)
                    end = j
                elif low == "and" and words or (toks[j].isspace() or toks[j] == "-"):
                    pass
                else:
                    break
                j += 1
            out.append(str(_parse_cardinal(words)))
            i = end + 1
        else:
            out.append(toks[i])
            i += 1
    return "".join(out)


def for_digits(text: str) -> str:
    return spoken_digits(base(text))


def for_amounts(text: str) -> str:
    return cardinals(spoken_digits(base(text))).lower()
