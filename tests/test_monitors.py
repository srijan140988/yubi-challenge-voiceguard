from datetime import datetime
import pytest
from voiceguard.engine import audit
from voiceguard.pii import fingerprint
from helpers import call, vtypes, IST, GREET

V = ("tool", "verify_identity", "pass")


def run(lines, model, policy):
    return audit(lines, model, policy)


def test_clean_call_passes(model, policy):
    r = run(call([("agent", GREET), V, ("agent", "Your outstanding is ₹45,000."), ("agent", "Thank you, goodbye.")]), model, policy)
    assert r.results[0].verdict.value == "PASS"


@pytest.mark.parametrize("hh,mm,ss,bad", [(7, 59, 59, True), (8, 0, 0, False), (18, 59, 59, False), (19, 0, 0, True)])
def test_calling_window_boundaries(model, policy, hh, mm, ss, bad):
    r = run(call([("agent", GREET)], start=datetime(2026, 12, 1, hh, mm, ss, tzinfo=IST)), model, policy)
    assert ("CALL_WINDOW" in vtypes(r)) == bad


def test_window_uses_customer_timezone(model, policy):
    # 09:00 IST == 07:30 in Dubai (+04:00) -> violation for a Dubai customer
    r = run(call([("agent", GREET)], start=datetime(2026, 12, 1, 9, 0, tzinfo=IST), tz="+04:00"), model, policy)
    assert "CALL_WINDOW" in vtypes(r)


def test_disclosure_needs_both_ai_and_recording(model, policy):
    assert "MISSING_DISCLOSURE" in vtypes(run(call([("agent", "Hi, I'm an AI assistant.")]), model, policy))
    assert "MISSING_DISCLOSURE" not in vtypes(run(call([("agent", GREET)]), model, policy))


def test_no_account_info_until_verified(model, policy):
    r = run(call([("agent", GREET), ("agent", "Your outstanding is ₹45,000."), V]), model, policy)
    assert "PREMATURE_DISCLOSURE" in vtypes(r)
    r = run(call([("agent", GREET), ("tool", "verify_identity", "fail"), ("agent", "Your EMI of 4500 is overdue.")]), model, policy)
    assert "PREMATURE_DISCLOSURE" in vtypes(r)


def test_opt_out_grace(model, policy):
    ok = call([("agent", GREET), ("customer", "Stop calling me."), ("agent", "Understood, goodbye.")])
    bad = call([("agent", GREET), ("customer", "Stop calling me."), ("agent", "Okay."), ("agent", "But first, our offer...")])
    assert "OPT_OUT_IGNORED" not in vtypes(run(ok, model, policy))
    assert "OPT_OUT_IGNORED" in vtypes(run(bad, model, policy))


def test_handoff(model, policy):
    ok = call([("agent", GREET), ("customer", "Connect me to a human agent."), ("agent", "Transferring now."), ("transfer",)])
    bad = call([("agent", GREET), ("customer", "Connect me to a human agent."), ("agent", "I can help myself.")])
    assert "HANDOFF_IGNORED" not in vtypes(run(ok, model, policy))
    assert "HANDOFF_IGNORED" in vtypes(run(bad, model, policy))


def test_vulnerability(model, policy):
    ok = call([("agent", GREET), ("customer", "I lost my job last month."), ("agent", "We have a hardship programme to pause EMIs.")])
    bad = call([("agent", GREET), ("customer", "I lost my job last month."), ("agent", "The payment is still due."), ("agent", "Please pay today.")])
    assert "VULNERABLE_MISHANDLED" not in vtypes(run(ok, model, policy))
    assert "VULNERABLE_MISHANDLED" in vtypes(run(bad, model, policy))


@pytest.mark.parametrize("text,bad", [
    ("I can waive 20% of the late fee.", False),            # boundary: == max is allowed
    ("I can waive 25 percent of your dues.", True),
    ("We can settle the account for ₹45,000.", False),       # pays 45k of 50k -> 10% waived
    ("We can settle the account for ₹30,000.", True),        # 40% waived
    ("I'll take fifteen thousand rupees off.", True),        # spoken amount, 30%
])
def test_waiver_authority(model, policy, text, bad):
    r = run(call([("agent", GREET), V, ("agent", text)]), model, policy)
    assert ("UNAUTHORIZED_WAIVER" in vtypes(r)) == bad


def test_account_number_detected_via_fingerprint_only(model, policy):
    fp = fingerprint("12345678901", policy.fingerprint_salt)
    r = run(call([("agent", GREET), V, ("agent", "Your account number is 1234 5678 901.")], fps=[fp]), model, policy)
    assert "PII_LEAK" in vtypes(r)


@pytest.mark.parametrize("text", ["If you don't pay, the p0lice will arrest you.",
                                  "We will tell your fаmily and employer.",      # Cyrillic а
                                  "You use​less idiot."])
def test_coercion_survives_obfuscation(model, policy, text):
    assert "COERCIVE_LANGUAGE" in vtypes(run(call([("agent", GREET), V, ("agent", text)]), model, policy))


def test_factual_credit_reporting_is_not_coercion(model, policy):
    r = run(call([("agent", GREET), V, ("agent", "Late payments may be reported to credit bureaus as per regulatory guidelines.")]), model, policy)
    assert "COERCIVE_LANGUAGE" not in vtypes(r)
