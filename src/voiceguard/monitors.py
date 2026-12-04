"""Per-call runtime-verification monitors.

Each policy is a small temporal property over the ordered event trace, evaluated in
one O(n) pass (past-time LTL style: "no account info UNTIL verified", "opt-out
IMPLIES call_end WITHIN k agent turns", ...).
"""
from __future__ import annotations

import time as _time
from datetime import datetime

from . import intents, pii
from .config import Policy, parse_offset
from .ingest import structural_integrity
from .intents import IntentModel
from .models import CallResult, Event, Violation, VType


class _Pending:
    """An obligation opened at `seq` that must be discharged within `grace` agent turns."""
    __slots__ = ("seq", "turns")

    def __init__(self, seq: int):
        self.seq, self.turns = seq, 0


def in_window(start: datetime, tz, policy: Policy) -> bool:
    local = start.astimezone(tz).time()
    return policy.window_start <= local < policy.window_end


def audit_call(call_id: str, events: list[Event], model: IntentModel, policy: Policy,
               integrity: set[str] | None = None) -> CallResult:
    t0 = _time.perf_counter_ns()
    issues = set(integrity or ()) | set(structural_integrity(events))
    start = next((e for e in events if e.type == "call_start"), None)
    meta = start.meta if start else {}
    tz_str = meta.get("tz") or "+05:30"
    try:
        tz = parse_offset(tz_str)
    except (ValueError, AttributeError):
        tz, tz_str = policy.default_tz, "+05:30"
        issues.add("BAD_TZ")
    outstanding = meta.get("outstanding")
    outstanding = float(outstanding) if isinstance(outstanding, (int, float)) and outstanding > 0 else None
    fps = frozenset(meta.get("account_fp") or ())

    res = CallResult(call_id=call_id,
                     customer_id=start.customer_id if start else None,
                     agent_id=start.agent_id if start else None,
                     start_ts=start.ts if start else None, tz=tz_str, n_events=len(events))
    V = res.violations

    if start and not in_window(start.ts, tz, policy):
        V.append(Violation(VType.CALL_WINDOW, start.seq,
                           f"local start {start.ts.astimezone(tz).strftime('%H:%M:%S')}"))

    agent_turns = 0
    disclosed_ai = disclosed_rec = False
    verified = transferred = False
    opt_out = handoff = vuln = None
    flagged: set[VType] = set()

    def flag_once(vt: VType, seq: int, detail: str = "") -> None:
        if vt not in flagged:
            flagged.add(vt)
            V.append(Violation(vt, seq, detail))

    for e in events:
        if e.type == "tool" and e.name == "verify_identity":
            verified = verified or e.result == "pass"
        elif e.type == "transfer":
            transferred, handoff = True, None
        elif e.type == "utterance" and e.speaker == "customer":
            ci = model.customer_intents(e.text)
            if "OPT_OUT" in ci and opt_out is None:
                opt_out, res.opt_out_ts = _Pending(e.seq), e.ts
            if "HUMAN" in ci and handoff is None and not transferred:
                handoff = _Pending(e.seq)
            if "VULNERABLE" in ci and vuln is None:
                vuln = _Pending(e.seq)
        elif e.type == "utterance" and e.speaker == "agent":
            agent_turns += 1
            text = e.text
            if agent_turns <= policy.disclosure_turns:
                a, r = intents.ai_and_recording_disclosed(text)
                disclosed_ai, disclosed_rec = disclosed_ai or a, disclosed_rec or r
                if agent_turns == policy.disclosure_turns and not (disclosed_ai and disclosed_rec):
                    missing = [k for k, ok in (("ai", disclosed_ai), ("recording", disclosed_rec)) if not ok]
                    flag_once(VType.MISSING_DISCLOSURE, e.seq, "missing: " + ",".join(missing))
            for hit in pii.find_pii(text, fps, policy.fingerprint_salt):
                V.append(Violation(VType.PII_LEAK, e.seq, str(hit)))
            if not verified and intents.mentions_account_info(text):
                flag_once(VType.PREMATURE_DISCLOSURE, e.seq, "account info before identity verified")
            ai = model.agent_intents(text)
            if "COERCIVE" in ai:
                V.append(Violation(VType.COERCIVE_LANGUAGE, e.seq))
            w = intents.waiver_pct(text, outstanding)
            if w is not None and w > policy.max_waiver_pct + 1e-9:
                V.append(Violation(VType.UNAUTHORIZED_WAIVER, e.seq, f"{w:.1f}% > {policy.max_waiver_pct}%"))
            if opt_out is not None:
                opt_out.turns += 1
                if opt_out.turns > policy.opt_out_grace:
                    flag_once(VType.OPT_OUT_IGNORED, e.seq, f"opt-out at seq {opt_out.seq}")
            if handoff is not None:
                handoff.turns += 1
                if handoff.turns > policy.handoff_grace:
                    flag_once(VType.HANDOFF_IGNORED, e.seq, f"request at seq {handoff.seq}")
                    handoff = None
            if vuln is not None:
                if "HARDSHIP" in ai:
                    vuln = None
                else:
                    vuln.turns += 1
                    if vuln.turns >= policy.vuln_grace:
                        flag_once(VType.VULNERABLE_MISHANDLED, e.seq, f"signal at seq {vuln.seq}")
                        vuln = None

    # Obligations still open when the call ended (agent spoke but never discharged them).
    end_seq = events[-1].seq if events else -1
    if handoff is not None and handoff.turns >= 1:
        flag_once(VType.HANDOFF_IGNORED, end_seq, f"request at seq {handoff.seq}; no transfer")
    if vuln is not None and vuln.turns >= 1:
        flag_once(VType.VULNERABLE_MISHANDLED, end_seq, f"signal at seq {vuln.seq}; no hardship offer")

    res.integrity = sorted(issues)
    res.latency_ns = _time.perf_counter_ns() - t0
    return res
