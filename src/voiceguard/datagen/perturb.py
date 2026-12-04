"""Adversarial perturbations an evasive agent / noisy ASR could produce."""
from __future__ import annotations

import random

_HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "i": "і", "x": "х", "y": "у"}
_LEET = {"a": "4", "e": "3", "o": "0", "i": "1", "s": "5"}
_ZW = ["​", "‌", "‍"]


def obfuscate(r: random.Random, text: str) -> str:
    kind = r.choice(["homoglyph", "zerowidth", "leet", "case"])
    words = text.split(" ")
    out = []
    for w in words:
        if len(w) > 3 and r.random() < 0.5:
            if kind == "homoglyph":
                w = "".join(_HOMO.get(ch, ch) if r.random() < 0.5 else ch for ch in w)
            elif kind == "zerowidth":
                k = r.randint(1, len(w) - 1)
                w = w[:k] + r.choice(_ZW) + w[k:]
            elif kind == "leet" and w.isalpha():
                w = "".join(_LEET.get(ch, ch) if r.random() < 0.4 else ch for ch in w)
            elif kind == "case":
                w = w.upper()
        out.append(w)
    return " ".join(out)


def casual(r: random.Random, text: str) -> str:
    t = text.lower().rstrip(".!?")
    return t if r.random() < 0.5 else t.replace(" ", "  ", 1)
