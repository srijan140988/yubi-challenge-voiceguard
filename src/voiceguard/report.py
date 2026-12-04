"""Report writers. Reports contain call ids, seq numbers and redacted details only —
never transcript text (asserted by tests/test_invariants.py::test_no_pii_in_report)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .engine import AuditRun
from .models import SEVERITY, VType


def summarise(run: AuditRun) -> dict:
    verdicts = Counter(r.verdict.value for r in run.results)
    by_type = Counter()
    for r in run.results:
        for vt in {v.type for v in r.violations}:
            by_type[vt.value] += 1
    integrity = Counter(i for r in run.results for i in set(r.integrity))
    return {
        "calls": len(run.results),
        "verdicts": dict(sorted(verdicts.items())),
        "calls_by_violation": {k: by_type[k] for k in sorted(by_type)},
        "severity": {k: SEVERITY[VType(k)] for k in sorted(by_type)},
        "integrity_flags": dict(sorted(integrity.items())),
        "quarantined_lines": run.quarantined,
        "duplicate_deliveries": run.duplicates,
    }


def write(run: AuditRun, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "verdicts.jsonl", "w", encoding="utf-8") as f:
        for r in run.results:
            f.write(json.dumps(r.to_dict(), sort_keys=True) + "\n")
    s = summarise(run)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=2, sort_keys=True) + "\n")
    return s
