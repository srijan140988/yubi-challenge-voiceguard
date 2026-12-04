"""Precision / recall against generator ground truth, at (call_id, violation_type) granularity."""
from __future__ import annotations

from collections import Counter

from .engine import AuditRun
from .models import VType


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def evaluate(run: AuditRun, labels: dict[str, list[str]]) -> dict:
    pred = {(r.call_id, v.type.value) for r in run.results for v in r.violations}
    gold = {(cid, t) for cid, ts in labels.items() for t in ts}
    per_type = {}
    for vt in VType:
        P = {x for x in pred if x[1] == vt.value}
        G = {x for x in gold if x[1] == vt.value}
        per_type[vt.value] = _prf(len(P & G), len(P - G), len(G - P))
    micro = _prf(len(pred & gold), len(pred - gold), len(gold - pred))
    # call-level: "does this call need human review?"
    pc = {r.call_id for r in run.results if r.violations}
    gc = {cid for cid, ts in labels.items() if ts}
    call_level = _prf(len(pc & gc), len(pc - gc), len(gc - pc))
    seen = {r.call_id for r in run.results}
    return {
        "per_type": per_type, "micro": micro, "call_level": call_level,
        "calls_in_labels": len(labels), "calls_audited_from_labels": len(seen & set(labels)),
        "gold_counts": dict(sorted(Counter(t for _, t in gold).items())),
    }


def format_table(ev: dict, title: str) -> str:
    rows = [f"\n{title}", f"{'violation':24s} {'P':>7s} {'R':>7s} {'F1':>7s} {'TP':>5s} {'FP':>5s} {'FN':>5s}"]
    for k, m in list(ev["per_type"].items()) + [("MICRO (all types)", ev["micro"]), ("CALL-LEVEL", ev["call_level"])]:
        rows.append(f"{k:24s} {m['precision']:7.3f} {m['recall']:7.3f} {m['f1']:7.3f} {m['tp']:5d} {m['fp']:5d} {m['fn']:5d}")
    return "\n".join(rows)
