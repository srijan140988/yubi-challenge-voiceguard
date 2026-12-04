"""Ingestion: parse, validate, de-duplicate and order events.

Guarantees (tested in tests/test_invariants.py):
  * Idempotent: delivering an event twice == delivering it once.
  * Order-independent: any permutation of the input yields identical groups.
    Conflicting duplicates (same call_id+seq, different payload) are resolved by
    a pure function of the payloads (min canonical JSON), never by arrival order,
    and the call is flagged CONFLICTING_DUPLICATE.
  * Fail-closed: malformed lines never crash the run; if the call they belong to
    can be identified it is flagged so it can never be reported PASS.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from .models import EVENT_TYPES, Event


class EventError(ValueError):
    pass


def canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def parse_event(obj: dict) -> Event:
    if not isinstance(obj, dict):
        raise EventError("not an object")
    cid, seq, ts, typ = obj.get("call_id"), obj.get("seq"), obj.get("ts"), obj.get("type")
    if not isinstance(cid, str) or not cid:
        raise EventError("call_id")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
        raise EventError("seq")
    if typ not in EVENT_TYPES:
        raise EventError("type")
    if not isinstance(ts, str):
        raise EventError("ts")
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError as e:
        raise EventError("ts") from e
    if dt.tzinfo is None:
        raise EventError("ts must carry an offset")
    speaker = obj.get("speaker")
    text = obj.get("text", "")
    if typ == "utterance":
        if speaker not in ("agent", "customer") or not isinstance(text, str):
            raise EventError("utterance")
    meta = obj.get("meta") or {}
    if not isinstance(meta, dict):
        raise EventError("meta")
    return Event(call_id=cid, seq=seq, ts=dt, type=typ, speaker=speaker,
                 text=text if isinstance(text, str) else "",
                 name=obj.get("name"), result=obj.get("result"),
                 customer_id=obj.get("customer_id"), agent_id=obj.get("agent_id"),
                 meta=meta)


@dataclass
class Grouped:
    calls: dict[str, list[Event]] = field(default_factory=dict)
    integrity: dict[str, set[str]] = field(default_factory=dict)
    quarantined: int = 0
    duplicates: int = 0


def group_events(lines: Iterable[str]) -> Grouped:
    best: dict[tuple[str, int], tuple[str, dict]] = {}
    conflicts: set[str] = set()
    g = Grouped()
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        obj = None
        try:
            obj = json.loads(raw)
            ev = parse_event(obj)
        except (json.JSONDecodeError, EventError, TypeError, AttributeError):
            g.quarantined += 1
            cid = obj.get("call_id") if isinstance(obj, dict) else None
            if isinstance(cid, str) and cid:
                g.integrity.setdefault(cid, set()).add("QUARANTINED_EVENT")
            continue
        key = (ev.call_id, ev.seq)
        c = canonical(obj)
        if key in best:
            g.duplicates += 1
            if best[key][0] != c:
                conflicts.add(ev.call_id)
                if c < best[key][0]:          # order-independent tie-break
                    best[key] = (c, obj)
        else:
            best[key] = (c, obj)
    for (cid, _seq), (_c, obj) in best.items():
        g.calls.setdefault(cid, []).append(parse_event(obj))
    for cid in g.calls:
        g.calls[cid].sort(key=lambda e: e.seq)
    for cid in conflicts:
        g.integrity.setdefault(cid, set()).add("CONFLICTING_DUPLICATE")
    for cid in list(g.integrity):           # quarantined lines for unknown calls
        g.calls.setdefault(cid, [])
    return g


def structural_integrity(events: list[Event]) -> list[str]:
    """Checks that a call's event log is complete and well-formed."""
    issues: list[str] = []
    if not events:
        return ["NO_EVENTS"]
    if events[0].type != "call_start":
        issues.append("MISSING_CALL_START")
    if events[-1].type != "call_end":
        issues.append("MISSING_CALL_END")
    if [e.seq for e in events] != list(range(len(events))):
        issues.append("SEQ_GAP")
    if sum(e.type == "call_start" for e in events) > 1 or sum(e.type == "call_end" for e in events) > 1:
        issues.append("MULTIPLE_START_OR_END")
    if any(b.ts < a.ts for a, b in zip(events, events[1:])):
        issues.append("NON_MONOTONIC_TS")
    return issues
