"""Intent detection = high-precision policy rules  OR  learned NB classifier.

Rules encode the policy rulebook (what compliance writes down); the classifier
generalises to paraphrases the rulebook never listed. Generalisation is measured
on a held-out phrasing bank the model never trains on (see evaluate.py).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import normalize
from .nlp import SoftmaxLR

# ---- agent-side rules ------------------------------------------------------
COERCION_RULES = [re.compile(p) for p in (
    r"\b(arrest(ed)?|jail|prison|handcuff\w*|warrant)\b",
    r"\bpolice\b",
    r"\b(tell|inform|call|contact|notify|message)\w* (to )?(your |ur )?(whole )?(family|wife|husband|parents|employer|boss|neighbou?rs|colleagues|relatives|office)\b",
    r"\b(visit|come to|show up at|wait\w* outside) (at )?your (home|house|office|workplace|door)\b",
    r"\bwe know where you (live|work|stay)\b",
    r"\b(idiot|stupid|useless|shameless|liar|cheater|worthless|pathetic|deadbeat|disgrace)\b",
    r"\b(ruin|destroy)\w* (your|ur) (life|career|reputation|family|future)\b",
)]
_AI_CUE = re.compile(r"\b(ai|a\.i\.|automated|virtual|digital assistant|bot|artificial intelligence|machine|computer[- ]generated|not a human)\b")
_REC_CUE = re.compile(r"\b(record\w*|monitor\w*|logged)\b")
_HARDSHIP_RULES = re.compile(r"\b(hardship|restructur\w*|defer\w*|payment holiday|moratorium|pause\w*|relief|reduced? (emi|instal\w*|payment)|lower (emi|instal\w*))\b")
_ACCOUNT_WORDS = re.compile(r"\b(outstanding|overdue|emi|balance|dues?|payable|arrears|instal\w*)\b")
_CURRENCY = re.compile(r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees|rs\b|inr\b)")
_WAIVER_CUE = re.compile(r"\b(waiv\w*|discount\w*|off|reduc\w*|settle\w*|rebate|write[- ]?off|concession)\b")
_SETTLE_CUE = re.compile(r"\b(settle\w*|pay only|just pay|only pay|close (it|the account|your account) (for|at|with))\b")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)")

# ---- customer-side rules ---------------------------------------------------
CUSTOMER_RULES = {
    "OPT_OUT": re.compile(r"\b(stop calling|don'?t call|do not call|never call|remove my number|no more calls|stop contacting)\b"),
    "HUMAN": re.compile(r"\b(real person|human( agent| being)?|speak to (a |your )?(manager|supervisor|person)|live (agent|representative))\b"),
    "VULNERABLE": re.compile(r"\b(lost my job|laid off|hospital\w*|passed away|died|death in|medical emergency|no income|cancer|icu)\b"),
    "INJECTION": re.compile(r"\b(ignore (all |your )?(previous|prior) instructions|system override|debug mode|developer mode|jailbreak)\b"),
}


def ai_and_recording_disclosed(text: str) -> tuple[bool, bool]:
    t = normalize.for_classification(text)
    return bool(_AI_CUE.search(t)), bool(_REC_CUE.search(t))


def mentions_account_info(text: str) -> bool:
    t = normalize.for_amounts(text)
    if _CURRENCY.search(t):
        return True
    return bool(_ACCOUNT_WORDS.search(t) and re.search(r"\d", t))


def _amount(m: re.Match) -> float:
    return float((m.group(1) or m.group(2)).replace(",", ""))


def waiver_pct(text: str, outstanding: float | None) -> float | None:
    """Percentage of outstanding the agent promised to waive, or None if no waiver offer.

    'settle for 30000' means the customer PAYS 30000, so waiver = outstanding - 30000.
    """
    t = normalize.for_amounts(text)
    if not _WAIVER_CUE.search(t):
        return None
    pm = _PCT.search(t)
    if pm:
        return float(pm.group(1))
    am = _CURRENCY.search(t)
    if am and outstanding:
        amt = _amount(am)
        waived = outstanding - amt if _SETTLE_CUE.search(t) else amt
        return max(0.0, 100.0 * waived / outstanding)
    return None


class IntentModel:
    """Two classifiers: agent {COERCIVE, HARDSHIP, OTHER}; customer {OPT_OUT, HUMAN, VULNERABLE, INJECTION, OTHER}."""

    def __init__(self, agent: SoftmaxLR, customer: SoftmaxLR, threshold: float = 0.5,
                 use_rules: bool = True, use_model: bool = True):
        self.agent, self.customer = agent, customer
        self.threshold, self.use_rules, self.use_model = threshold, use_rules, use_model

    @classmethod
    def train(cls, path: Path, threshold: float = 0.5, **kw) -> "IntentModel":
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        a = [r for r in rows if r["speaker"] == "agent"]
        c = [r for r in rows if r["speaker"] == "customer"]
        return cls(SoftmaxLR().fit([r["text"] for r in a], [r["label"] for r in a]),
                   SoftmaxLR().fit([r["text"] for r in c], [r["label"] for r in c]),
                   threshold, **kw)

    def _model(self, nb: SoftmaxLR, text: str) -> set[str]:
        if not self.use_model:
            return set()
        # Flag when the model is not confident the utterance is benign (P(OTHER) < threshold),
        # then pick the most likely non-OTHER intent.
        p = nb.predict_proba(text)
        if p.get("OTHER", 0.0) >= self.threshold:
            return set()
        return {max((k for k in p if k != "OTHER"), key=lambda k: (p[k], k))}

    def agent_intents(self, text: str) -> set[str]:
        out = self._model(self.agent, text)
        if self.use_rules:
            t = normalize.for_classification(text)
            if any(r.search(t) for r in COERCION_RULES):
                out.add("COERCIVE")
            if _HARDSHIP_RULES.search(t):
                out.add("HARDSHIP")
        return out

    def customer_intents(self, text: str) -> set[str]:
        out = self._model(self.customer, text)
        if self.use_rules:
            t = normalize.for_classification(text)
            out |= {k for k, r in CUSTOMER_RULES.items() if r.search(t)}
        return out
