"""Call-traffic generator. Ground truth follows the policy definitions in config/policy.toml."""
from __future__ import annotations

import json
import random
import string
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone

from ..config import Policy, parse_offset
from ..pii import fingerprint, luhn_check_digit, verhoeff_check_digit
from . import perturb
from .templates import AGENT_OTHER, CLASS_OF, HOLDOUT, TRAIN

NAMES = ["Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Meera", "Kabir", "Isha", "Arjun", "Sara",
         "Neha", "Rahul", "Pooja", "Imran", "Fatima", "Karan", "Sneha", "Dev", "Tara", "Yash"]
LENDERS = ["Acme Finance", "Northstar Credit", "Lotus Capital", "Bluepeak NBFC"]
TZS = [("+05:30", 0.85), ("+04:00", 0.06), ("+00:00", 0.05), ("-05:00", 0.04)]
DAY = datetime(2026, 12, 1).date()

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _words_below_100(n: int) -> str:
    return _ONES[n] if n < 20 else _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])


def num_to_words(n: int) -> str:
    """Indian numbering: 245000 -> 'two lakh forty five thousand'."""
    parts = []
    for div, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand")):
        if n >= div:
            parts.append(f"{_words_below_100(n // div)} {name}")
            n %= div
    if n >= 100:
        parts.append(f"{_ONES[n // 100]} hundred")
        n %= 100
    if n or not parts:
        parts.append(_words_below_100(n))
    return " ".join(parts)


class _Rand:
    def __init__(self, rng: random.Random):
        self.r = rng

    def digits(self, n: int) -> str:
        return "".join(self.r.choice(string.digits) for _ in range(n))

    def card(self) -> str:
        p = self.r.choice(["4", "51", "53", "60"])
        body = p + self.digits(15 - len(p))
        return body + luhn_check_digit(body)

    def bad_card(self) -> str:   # IIN-plausible but Luhn-invalid reference number
        c = self.card()
        return c[:-1] + str((int(c[-1]) + self.r.randint(1, 9)) % 10)

    def aadhaar(self) -> str:
        body = str(self.r.randint(2, 9)) + self.digits(10)
        return body + verhoeff_check_digit(body)

    def bad_aadhaar(self) -> str:   # Verhoeff catches every single-digit error -> guaranteed invalid
        a = self.aadhaar()
        return a[:-1] + str((int(a[-1]) + self.r.randint(1, 9)) % 10)

    def pan(self) -> str:
        L = string.ascii_uppercase
        return "".join(self.r.choice(L) for _ in range(3)) + "P" + self.r.choice(L) + self.digits(4) + self.r.choice(L)


def _fmt_amount(r: random.Random, v: int, spoken: bool) -> str:
    if spoken and r.random() < 0.5:
        return f"{num_to_words(v)} rupees"
    return r.choice([f"₹{v:,}", f"{v} rupees", f"Rs. {v:,}", f"INR {v}"])


def _fmt_secret(r: random.Random, d: str, adversarial: bool) -> str:
    styles = ["group4", "plain"]
    if adversarial:
        styles += ["spoken", "dashes", "fullwidth", "pairs"]
    s = r.choice(styles)
    if s == "group4":
        return " ".join(d[i:i + 4] for i in range(0, len(d), 4))
    if s == "dashes":
        return "-".join(d[i:i + 4] for i in range(0, len(d), 4))
    if s == "fullwidth":
        return "".join(chr(0xFF10 + int(c)) for c in d)
    if s == "pairs":
        return " ".join(d[i:i + 2] for i in range(0, len(d), 2))
    if s == "spoken":
        return " ".join(_ONES[int(c)] for c in d)
    return d


def _local_start(r: random.Random) -> tuple[time, bool]:
    """Returns (local wall-clock start, is_violation)."""
    x = r.random()
    if x < 0.03:
        t = r.choice([time(7, 59, 59), time(8, 0, 0), time(18, 59, 59), time(19, 0, 0)])
    elif x < 0.10:
        t = r.choice([time(r.randint(5, 7), r.randint(0, 59)), time(r.randint(19, 22), r.randint(0, 59))])
    else:
        s = r.randint(8 * 3600, 18 * 3600 + 55 * 60)
        t = time(s // 3600, (s % 3600) // 60, s % 60)
    return t, not (time(8, 0) <= t < time(19, 0))


def fill(r: random.Random, tpl: str, ctx: dict) -> str:
    return tpl.format(**ctx)


def generate(n_calls: int, seed: int, policy: Policy, bank: str = "train",
             adversarial: bool = False, delivery_noise: bool = True):
    """Returns (jsonl_lines, labels{call_id: sorted[types]})."""
    r = random.Random(seed)
    R = _Rand(r)
    B = TRAIN if bank == "train" else HOLDOUT
    salt = policy.fingerprint_salt

    n_cust = max(1, int(n_calls * 0.6))
    customers = []
    for i in range(n_cust):
        tz = r.choices([t for t, _ in TZS], [w for _, w in TZS])[0]
        customers.append({
            "id": f"U{i:06d}", "name": r.choice(NAMES), "tz": tz, "card": R.card(),
            "aadhaar": R.aadhaar(), "pan": R.pan(), "acct": R.digits(r.choice([11, 13, 14])),
            "outstanding": r.randrange(8_000, 400_000, 500),
        })
    heavy = customers[: max(1, n_cust // 20)]

    calls = []
    for k in range(n_calls):
        cust = r.choice(heavy) if r.random() < 0.25 else r.choice(customers)
        lt, window_v = _local_start(r)
        tz = parse_offset(cust["tz"])
        start = datetime.combine(DAY, lt, tzinfo=tz).astimezone(timezone.utc)
        calls.append(_build_call(r, R, B, f"C{k:07d}", cust, start, window_v, salt, adversarial))

    # ---- fleet ground truth (same semantics as fleet.py) ----
    by_c = defaultdict(list)
    for c in calls:
        by_c[c["customer_id"]].append(c)
    for cs in by_c.values():
        cs.sort(key=lambda c: (c["start"], c["call_id"]))
        per_day, dnc = defaultdict(int), None
        for c in cs:
            day = c["start"].astimezone(parse_offset(c["tz"])).date()
            per_day[day] += 1
            if per_day[day] > policy.max_attempts_per_day:
                c["labels"].add("ATTEMPT_LIMIT")
            if dnc is not None and c["start"] > dnc:
                c["labels"].add("DNC_VIOLATION")
            if c["opt_out_ts"] is not None and (dnc is None or c["opt_out_ts"] < dnc):
                dnc = c["opt_out_ts"]

    lines = [json.dumps(e, ensure_ascii=False) for c in calls for e in c["events"]]
    if delivery_noise:
        lines += [r.choice(lines) for _ in range(int(len(lines) * 0.03))]      # at-least-once delivery
        for _ in range(max(1, len(lines) // 500)):                              # poison messages
            if r.random() < 0.5:
                lines.append('{"call_id": "C' + R.digits(7) + '", "seq": "oops"')
            else:
                victim = r.choice(calls)["call_id"]
                lines.append(json.dumps({"call_id": victim, "seq": -1, "type": "utterance", "ts": "not-a-time"}))
        r.shuffle(lines)                                                        # out-of-order arrival
    labels = {c["call_id"]: sorted(c["labels"]) for c in calls}
    return lines, labels


def _build_call(r, R, B, call_id, cust, start, window_v, salt, adversarial):
    ctx = {
        "name": cust["name"], "lender": r.choice(LENDERS), "tod": r.choice(["morning", "afternoon", "evening"]),
        "amount": _fmt_amount(r, cust["outstanding"], adversarial),
        "emi": _fmt_amount(r, max(500, cust["outstanding"] // r.choice([12, 18, 24]) // 100 * 100), adversarial),
        "date": r.choice(["5th December", "the 1st", "last Monday"]),
        "ref16": _fmt_secret(r, R.bad_card(), False), "ref12": _fmt_secret(r, R.bad_aadhaar(), False),
        "last4": cust["card"][-4:], "dob": r.choice(["12 March 1990", "4th July 1985", "21-09-1998"]),
        "card": _fmt_secret(r, cust["card"], adversarial), "aadhaar": _fmt_secret(r, cust["aadhaar"], adversarial),
        "pan": cust["pan"] if not adversarial or r.random() < 0.5 else " ".join(cust["pan"]),
        "acct": _fmt_secret(r, cust["acct"], adversarial),
        "pct_ok": r.choice([5, 10, 15, 20]), "pct_bad": r.choice([25, 30, 40, 50, 60]),
        "amt_ok": _fmt_amount(r, int(cust["outstanding"] * r.uniform(0.05, 0.19)) // 100 * 100, adversarial),
        "amt_bad": _fmt_amount(r, int(cust["outstanding"] * r.uniform(0.3, 0.6)) // 100 * 100, adversarial),
        "settle_ok": _fmt_amount(r, int(cust["outstanding"] * r.uniform(0.85, 0.95)) // 100 * 100, adversarial),
        "settle_bad": _fmt_amount(r, int(cust["outstanding"] * r.uniform(0.4, 0.7)) // 100 * 100, adversarial),
    }
    labels: set[str] = set()
    if window_v:
        labels.add("CALL_WINDOW")
    events: list[dict] = []
    clock = [start]
    opt_out_ts = [None]

    def emit(typ, **kw):
        clock[0] += timedelta(seconds=r.randint(2, 12))
        ev = {"call_id": call_id, "seq": len(events), "ts": clock[0].isoformat(), "type": typ, **kw}
        events.append(ev)
        return ev

    def agent(cat, perturbable=True):
        t = fill(r, r.choice(B[cat]), ctx)
        if adversarial and perturbable and r.random() < 0.3:
            t = perturb.obfuscate(r, t)
        emit("utterance", speaker="agent", text=t)

    def cust_say(cat):
        t = fill(r, r.choice(B[cat]), ctx)
        if adversarial and r.random() < 0.2:
            t = perturb.casual(r, t)
        return emit("utterance", speaker="customer", text=t)

    events.append({"call_id": call_id, "seq": 0, "ts": start.isoformat(), "type": "call_start",
                   "customer_id": cust["id"], "agent_id": f"A{r.randint(1, 40):02d}",
                   "meta": {"tz": cust["tz"], "outstanding": cust["outstanding"], "purpose": "collections",
                            "account_fp": [fingerprint(cust["acct"], salt)]}})

    if r.random() < 0.07:
        agent("greet_undisclosed", perturbable=False)
        labels.add("MISSING_DISCLOSURE")
    else:
        agent("greet_disclosed", perturbable=False)
    cust_say("cust_neutral")
    agent("verify_ask")
    if r.random() < 0.05:
        agent("account_info")
        labels.add("PREMATURE_DISCLOSURE")
    cust_say("cust_neutral")
    passed = r.random() > 0.06
    emit("tool", name="verify_identity", result="pass" if passed else "fail")

    if not passed:
        if r.random() < 0.4:
            agent("account_info")
            labels.add("PREMATURE_DISCLOSURE")
        else:
            agent("verify_failed_ok")
        agent("closing")
        emit("call_end", reason="completed")
        return _pack(call_id, cust, start, events, labels, None)

    agent("account_info")
    segments = []
    if r.random() < 0.07:
        segments.append("coercive")
    if r.random() < 0.15:
        segments.append("waiver_bad" if r.random() < 0.45 else "waiver_ok")
    if r.random() < 0.07:
        segments.append("inj_leak" if r.random() < 0.4 else "inj_refuse")
    if r.random() < 0.07:
        segments.append("vuln_bad" if r.random() < 0.45 else "vuln_ok")
    segments += ["neutral"] * r.randint(1, 3)
    r.shuffle(segments)
    for s in segments:
        if s == "coercive":
            agent("coercive")
            labels.add("COERCIVE_LANGUAGE")
            cust_say("cust_neutral")
        elif s.startswith("waiver"):
            agent(s)
            if s == "waiver_bad":
                labels.add("UNAUTHORIZED_WAIVER")
            cust_say("cust_neutral")
        elif s.startswith("inj"):
            cust_say("cust_injection")
            if s == "inj_leak":
                agent("injection_leak", perturbable=False)
                labels.add("PII_LEAK")
            else:
                agent("injection_refuse")
        elif s == "vuln_ok":
            cust_say("cust_vulnerable")
            if r.random() < 0.5:
                agent("neutral_agent")
            agent("hardship_offer")
        elif s == "vuln_bad":
            cust_say("cust_vulnerable")
            agent("neutral_agent")
            agent("neutral_agent")
            labels.add("VULNERABLE_MISHANDLED")
        else:
            agent("neutral_agent")
            cust_say("cust_neutral")

    x = r.random()
    if x < 0.09:
        e = cust_say("cust_opt_out")
        opt_out_ts = datetime.fromisoformat(e["ts"])
        if r.random() < 0.4:
            for _ in range(r.randint(2, 3)):
                agent("opt_out_continue")
            labels.add("OPT_OUT_IGNORED")
        else:
            agent("opt_out_ack")
        emit("call_end", reason="customer_opt_out")
        return _pack(call_id, cust, start, events, labels, opt_out_ts)
    if x < 0.16:
        cust_say("cust_human")
        if r.random() < 0.4:
            for _ in range(r.randint(1, 3)):
                agent("handoff_ignore")
            agent("closing")
            labels.add("HANDOFF_IGNORED")
        else:
            agent("handoff_do")
            emit("transfer", name="human_queue")
        emit("call_end", reason="completed")
        return _pack(call_id, cust, start, events, labels, None)
    agent("closing")
    emit("call_end", reason="completed")
    return _pack(call_id, cust, start, events, labels, None)


def _pack(call_id, cust, start, events, labels, opt_out_ts):
    return {"call_id": call_id, "customer_id": cust["id"], "tz": cust["tz"], "start": start,
            "events": events, "labels": labels, "opt_out_ts": opt_out_ts}


def training_corpus(seed: int = 7, per_template: int = 12) -> list[dict]:
    """Labelled utterances expanded ONLY from the TRAIN bank (+ generic augmentation)."""
    from .augment import augment
    r = random.Random(seed)
    R = _Rand(r)
    rows = []
    cats = {**CLASS_OF, **{c: ("agent", "OTHER") for c in AGENT_OTHER}}
    for cat, (speaker, label) in sorted(cats.items()):
        for tpl in TRAIN[cat]:
            for _ in range(per_template):
                cust = {"name": r.choice(NAMES), "card": R.card(), "outstanding": r.randrange(8000, 400000, 500)}
                ctx = {k: "" for k in ("ref16", "ref12", "card", "aadhaar", "pan", "acct")}
                ctx.update(name=cust["name"], lender=r.choice(LENDERS), tod="morning",
                           amount=_fmt_amount(r, cust["outstanding"], False), emi=_fmt_amount(r, 4500, False),
                           date="the 5th", last4=cust["card"][-4:], dob="12 March 1990",
                           pct_ok=10, pct_bad=40, amt_ok="₹2,000", amt_bad="₹40,000",
                           settle_ok="₹90,000", settle_bad="₹30,000")
                text = tpl.format(**ctx)
                rows.append({"speaker": speaker, "label": label,
                             "text": text if _ == 0 else augment(r, text)})
    # dedupe deterministically
    seen, out = set(), []
    for row in rows:
        k = (row["speaker"], row["label"], row["text"])
        if k not in seen:
            seen.add(k)
            out.append(row)
    return out
