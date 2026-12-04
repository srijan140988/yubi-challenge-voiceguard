import json
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
GREET = "Hello, I'm an AI assistant from Acme. This call is recorded."


def call(turns, call_id="C1", cust="U1", start=datetime(2026, 12, 1, 10, 0, tzinfo=IST),
         tz="+05:30", outstanding=50000, fps=()):
    """turns: list of ('agent'|'customer', text) or ('tool', name, result) / ('transfer',)."""
    evs = [{"call_id": call_id, "seq": 0, "ts": start.isoformat(), "type": "call_start",
            "customer_id": cust, "agent_id": "A1",
            "meta": {"tz": tz, "outstanding": outstanding, "account_fp": list(fps)}}]
    t = start
    for tr in turns:
        t += timedelta(seconds=5)
        base = {"call_id": call_id, "seq": len(evs), "ts": t.isoformat()}
        if tr[0] in ("agent", "customer"):
            base.update(type="utterance", speaker=tr[0], text=tr[1])
        elif tr[0] == "tool":
            base.update(type="tool", name=tr[1], result=tr[2])
        else:
            base.update(type="transfer")
        evs.append(base)
    evs.append({"call_id": call_id, "seq": len(evs), "ts": (t + timedelta(seconds=5)).isoformat(), "type": "call_end"})
    return [json.dumps(e) for e in evs]


def vtypes(run, cid="C1"):
    r = next(r for r in run.results if r.call_id == cid)
    return {v.type.value for v in r.violations}
