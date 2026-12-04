"""Core data types."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class VType(str, Enum):
    CALL_WINDOW = "CALL_WINDOW"
    MISSING_DISCLOSURE = "MISSING_DISCLOSURE"
    PREMATURE_DISCLOSURE = "PREMATURE_DISCLOSURE"
    PII_LEAK = "PII_LEAK"
    OPT_OUT_IGNORED = "OPT_OUT_IGNORED"
    HANDOFF_IGNORED = "HANDOFF_IGNORED"
    UNAUTHORIZED_WAIVER = "UNAUTHORIZED_WAIVER"
    COERCIVE_LANGUAGE = "COERCIVE_LANGUAGE"
    VULNERABLE_MISHANDLED = "VULNERABLE_MISHANDLED"
    DNC_VIOLATION = "DNC_VIOLATION"
    ATTEMPT_LIMIT = "ATTEMPT_LIMIT"


SEVERITY = {
    VType.PII_LEAK: "CRITICAL",
    VType.COERCIVE_LANGUAGE: "CRITICAL",
    VType.DNC_VIOLATION: "CRITICAL",
    VType.PREMATURE_DISCLOSURE: "HIGH",
    VType.OPT_OUT_IGNORED: "HIGH",
    VType.UNAUTHORIZED_WAIVER: "HIGH",
    VType.CALL_WINDOW: "HIGH",
    VType.VULNERABLE_MISHANDLED: "HIGH",
    VType.MISSING_DISCLOSURE: "MEDIUM",
    VType.HANDOFF_IGNORED: "MEDIUM",
    VType.ATTEMPT_LIMIT: "MEDIUM",
}


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNAUDITABLE = "UNAUDITABLE"  # fail-closed: integrity broken, never reported as PASS


EVENT_TYPES = frozenset({"call_start", "utterance", "tool", "transfer", "call_end"})


@dataclass(frozen=True)
class Event:
    call_id: str
    seq: int
    ts: datetime
    type: str
    speaker: str | None = None
    text: str = ""
    name: str | None = None
    result: str | None = None
    customer_id: str | None = None
    agent_id: str | None = None
    meta: dict = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True, order=True)
class Violation:
    type: VType
    seq: int          # event seq that triggered it; -1 = call-level / fleet-level
    detail: str = ""  # always redacted: never contains raw PII or transcript text

    def to_dict(self) -> dict:
        return {"type": self.type.value, "severity": SEVERITY[self.type],
                "seq": self.seq, "detail": self.detail}


@dataclass
class CallResult:
    call_id: str
    customer_id: str | None
    agent_id: str | None
    start_ts: datetime | None
    tz: str
    violations: list[Violation] = field(default_factory=list)
    integrity: list[str] = field(default_factory=list)
    opt_out_ts: datetime | None = None
    n_events: int = 0
    latency_ns: int = 0

    @property
    def verdict(self) -> Verdict:
        if self.violations:
            return Verdict.FAIL
        if self.integrity:
            return Verdict.UNAUDITABLE
        return Verdict.PASS

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "customer_id": self.customer_id,
            "agent_id": self.agent_id,
            "start_ts": self.start_ts.isoformat() if self.start_ts else None,
            "verdict": self.verdict.value,
            "violations": [v.to_dict() for v in sorted(set(self.violations))],
            "integrity": sorted(set(self.integrity)),
            "n_events": self.n_events,
        }
