"""Deterministic softmax logistic regression over word + char n-grams (stdlib only).

Why not an LLM: the auditor must be reproducible bit-for-bit, run offline in a
container, and cost ~0 per call at 100k calls/day. Why not Naive Bayes: we tried it
first (see SUBMISSION.md, AI audit log) — with a small corpus its length bias and
uniform priors made short out-of-vocabulary utterances ("Fine.", "Haan") land in a
random minority class. Logistic regression learns a bias term, so text it knows
nothing about falls back to the majority class (OTHER), which is the safe default.
"""
from __future__ import annotations

import math
import random
import re

from . import normalize

_WORD = re.compile(r"[a-z0-9%₹']+")


def features(text: str) -> set[str]:
    t = normalize.for_classification(text)
    words = _WORD.findall(t)
    feats = {"w:" + w for w in words}
    feats |= {"b:" + a + "_" + b for a, b in zip(words, words[1:])}
    padded = " " + " ".join(words) + " "
    for n in (3, 4, 5):
        feats |= {"c:" + padded[i:i + n] for i in range(len(padded) - n + 1)}
    return feats


class SoftmaxLR:
    def __init__(self, epochs: int = 30, lr: float = 0.2, l2: float = 1e-4, seed: int = 13):
        self.epochs, self.lr, self.l2, self.seed = epochs, lr, l2, seed
        self.labels: list[str] = []
        self.w: dict[str, dict[str, float]] = {}
        self.b: dict[str, float] = {}

    def _scores(self, feats) -> dict[str, float]:
        n = math.sqrt(len(feats)) or 1.0          # length-normalised presence features
        return {y: self.b[y] + sum(self.w[y].get(f, 0.0) for f in feats) / n for y in self.labels}

    @staticmethod
    def _softmax(s: dict[str, float]) -> dict[str, float]:
        m = max(s.values())
        e = {k: math.exp(v - m) for k, v in s.items()}
        z = sum(e.values())
        return {k: v / z for k, v in e.items()}

    def fit(self, texts: list[str], labels: list[str]) -> "SoftmaxLR":
        self.labels = sorted(set(labels))
        self.w = {y: {} for y in self.labels}
        self.b = {y: 0.0 for y in self.labels}
        data = [(features(t), y) for t, y in zip(texts, labels)]
        order = list(range(len(data)))
        rng = random.Random(self.seed)
        for ep in range(self.epochs):
            rng.shuffle(order)
            lr = self.lr / (1 + 0.1 * ep)
            for i in order:
                feats, y = data[i]
                p = self._softmax(self._scores(feats))
                n = math.sqrt(len(feats)) or 1.0
                for c in self.labels:
                    g = p[c] - (1.0 if c == y else 0.0)
                    if abs(g) < 1e-6:
                        continue
                    wc = self.w[c]
                    for f in feats:
                        wc[f] = wc.get(f, 0.0) * (1 - lr * self.l2) - lr * g / n
                    self.b[c] -= lr * g
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        return self._softmax(self._scores(features(text)))
