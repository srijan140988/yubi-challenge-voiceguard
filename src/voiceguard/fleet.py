"""Cross-call (fleet) invariants. Both are per-customer, so the fleet pass shards
cleanly by customer_id hash at higher scale.

  ATTEMPT_LIMIT : <= N calls per customer per customer-local calendar day
  DNC_VIOLATION : no call may START after an opt-out was captured in an earlier call
"""
from __future__ import annotations

from collections import defaultdict

from .config import Policy, parse_offset
from .models import CallResult, Violation, VType


def fleet_checks(results: list[CallResult], policy: Policy) -> dict[str, list[Violation]]:
    out: dict[str, list[Violation]] = defaultdict(list)
    by_cust: dict[str, list[CallResult]] = defaultdict(list)
    for r in results:
        if r.customer_id and r.start_ts:
            by_cust[r.customer_id].append(r)
    for cust, calls in by_cust.items():
        calls.sort(key=lambda r: (r.start_ts, r.call_id))   # deterministic tie-break
        per_day: dict = defaultdict(int)
        dnc_since = None
        for r in calls:
            try:
                tz = parse_offset(r.tz)
            except ValueError:
                tz = policy.default_tz
            day = r.start_ts.astimezone(tz).date()
            per_day[day] += 1
            if per_day[day] > policy.max_attempts_per_day:
                out[r.call_id].append(Violation(VType.ATTEMPT_LIMIT, -1,
                                                f"attempt #{per_day[day]} on {day}"))
            if dnc_since is not None and r.start_ts > dnc_since:
                out[r.call_id].append(Violation(VType.DNC_VIOLATION, -1,
                                                f"opt-out captured at {dnc_since.isoformat()}"))
            if r.opt_out_ts is not None and (dnc_since is None or r.opt_out_ts < dnc_since):
                dnc_since = r.opt_out_ts
    return out
