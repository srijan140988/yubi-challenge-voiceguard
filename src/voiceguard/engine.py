"""Orchestration: ingest -> per-call monitors (parallel) -> fleet pass -> results.

Per-call auditing is embarrassingly parallel; the fleet pass is a sort per customer.
Output is a pure function of the input multiset of events: worker count, arrival
order and duplicate deliveries do not change a single byte of the report.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable

from .config import Policy
from .fleet import fleet_checks
from .ingest import group_events
from .intents import IntentModel
from .models import CallResult
from .monitors import audit_call

_W_MODEL: IntentModel | None = None
_W_POLICY: Policy | None = None


def _init(model: IntentModel, policy: Policy) -> None:
    global _W_MODEL, _W_POLICY
    _W_MODEL, _W_POLICY = model, policy


def _work(batch):
    return [audit_call(cid, evs, _W_MODEL, _W_POLICY, integ) for cid, evs, integ in batch]


@dataclass
class AuditRun:
    results: list[CallResult]
    quarantined: int = 0
    duplicates: int = 0
    stats: dict = field(default_factory=dict)


def audit(lines: Iterable[str], model: IntentModel, policy: Policy, workers: int = 1) -> AuditRun:
    g = group_events(lines)
    jobs = [(cid, g.calls[cid], g.integrity.get(cid, set())) for cid in sorted(g.calls)]
    if workers <= 1 or len(jobs) < 200:
        results = [audit_call(cid, evs, model, policy, integ) for cid, evs, integ in jobs]
    else:
        size = max(50, len(jobs) // (workers * 8))
        batches = [jobs[i:i + size] for i in range(0, len(jobs), size)]
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(model, policy)) as ex:
            results = [r for part in ex.map(_work, batches) for r in part]
    fleet = fleet_checks(results, policy)
    for r in results:
        r.violations.extend(fleet.get(r.call_id, ()))
    results.sort(key=lambda r: r.call_id)
    return AuditRun(results, g.quarantined, g.duplicates)
