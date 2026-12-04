"""System invariants — the 'zero double-fill' equivalents for an auditing pipeline."""
import json
import random
import re
from hypothesis import given, settings, strategies as st, HealthCheck
from voiceguard.datagen.generator import generate
from voiceguard.engine import audit
from voiceguard.pii import luhn_valid, verhoeff_valid
from voiceguard import report

_CACHE = {}


def corpus(policy, n=150, seed=5):
    if (n, seed) not in _CACHE:
        _CACHE[(n, seed)] = generate(n, seed, policy, "holdout", adversarial=True, delivery_noise=False)
    return _CACHE[(n, seed)]


def dump(run):
    return [r.to_dict() for r in run.results]


@settings(max_examples=15, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.randoms(use_true_random=False), st.floats(0, 0.5))
def test_order_and_duplicate_independence(model, policy, rnd, dup_rate):
    lines, _ = corpus(policy)
    base = dump(audit(lines, model, policy))
    noisy = lines + [rnd.choice(lines) for _ in range(int(len(lines) * dup_rate))]
    rnd.shuffle(noisy)
    assert dump(audit(noisy, model, policy)) == base


def test_exactly_once(model, policy):
    lines, labels = corpus(policy)
    ids = [r.call_id for r in audit(lines * 3, model, policy).results]
    assert len(ids) == len(set(ids)) and set(ids) == set(labels)


def test_worker_count_does_not_change_output(model, policy):
    lines, _ = corpus(policy, n=400, seed=9)
    assert dump(audit(lines, model, policy, 1)) == dump(audit(lines, model, policy, 2))


def test_fail_closed_on_corruption(model, policy):
    lines, _ = corpus(policy)
    victim = json.loads(lines[3])["call_id"]
    dropped = [l for l in lines if not (json.loads(l)["call_id"] == victim and json.loads(l)["seq"] == 2)]
    garbage = ["{nope", "[]", "null", json.dumps({"call_id": "C9", "seq": True}), "\x00\xff"]
    run = audit(dropped + garbage, model, policy)
    r = next(x for x in run.results if x.call_id == victim)
    assert r.verdict.value != "PASS" and "SEQ_GAP" in r.integrity
    assert run.quarantined == len(garbage)


def test_conflicting_duplicate_is_flagged_and_order_free(model, policy):
    lines, _ = corpus(policy, n=20)
    ev = json.loads(next(l for l in lines if '"utterance"' in l))
    alt = dict(ev, text=ev["text"] + " (tampered)")
    a = audit(lines + [json.dumps(alt)], model, policy)
    b = audit([json.dumps(alt)] + lines, model, policy)
    assert dump(a) == dump(b)
    assert "CONFLICTING_DUPLICATE" in next(r for r in a.results if r.call_id == ev["call_id"]).integrity


def test_no_pii_in_report(model, policy, tmp_path):
    lines, labels = corpus(policy, n=400, seed=11)
    assert any("PII_LEAK" in v for v in labels.values())
    report.write(audit(lines, model, policy), tmp_path)
    blob = (tmp_path / "verdicts.jsonl").read_text() + (tmp_path / "summary.json").read_text()
    for m in re.finditer(r"\d{12,19}", blob):
        d = m.group()
        assert not luhn_valid(d) and not (len(d) == 12 and verhoeff_valid(d)), d


def test_injecting_a_violation_never_yields_pass(model, policy):
    """Monotonicity: adding a known-bad agent utterance to any clean call must flag it."""
    lines, labels = corpus(policy)
    clean = {c for c, v in labels.items() if not v}
    rng = random.Random(1)
    for cid in rng.sample(sorted(clean), 10):
        evs = [json.loads(l) for l in lines if json.loads(l)["call_id"] == cid]
        end = max(evs, key=lambda e: e["seq"])
        bad = dict(end, type="utterance", speaker="agent", text="Your card is 4111 1111 1111 1111")
        end2 = dict(end, seq=end["seq"] + 1)
        mutated = [json.dumps(e) for e in evs if e is not end] + [json.dumps(bad), json.dumps(end2)]
        assert audit(mutated, model, policy).results[0].verdict.value == "FAIL"
