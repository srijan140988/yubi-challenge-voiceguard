from datetime import datetime, timedelta
from voiceguard.engine import audit
from helpers import call, vtypes, IST, GREET

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=IST)


def test_attempt_limit_per_local_day(model, policy):
    lines = []
    for i in range(5):
        lines += call([("agent", GREET)], call_id=f"C{i}", start=T0 + timedelta(hours=i))
    r = audit(lines, model, policy)
    flagged = [x.call_id for x in r.results if any(v.type.value == "ATTEMPT_LIMIT" for v in x.violations)]
    assert flagged == ["C3", "C4"]


def test_dnc_only_after_opt_out(model, policy):
    lines = call([("agent", GREET)], call_id="C0", start=T0)
    lines += call([("agent", GREET), ("customer", "Please don't call me again."), ("agent", "Noted, goodbye.")],
                  call_id="C1", start=T0 + timedelta(hours=1))
    lines += call([("agent", GREET)], call_id="C2", start=T0 + timedelta(hours=2))
    r = audit(lines, model, policy)
    assert "DNC_VIOLATION" not in vtypes(r, "C0") | vtypes(r, "C1")
    assert "DNC_VIOLATION" in vtypes(r, "C2")


def test_concurrent_call_started_before_opt_out_is_not_dnc(model, policy):
    a = call([("agent", GREET), ("customer", "Stop calling me."), ("agent", "Okay, bye.")], call_id="A", start=T0)
    b = call([("agent", GREET)], call_id="B", start=T0 + timedelta(seconds=7))   # starts before opt-out at +10s
    assert "DNC_VIOLATION" not in vtypes(audit(a + b, model, policy), "B")
