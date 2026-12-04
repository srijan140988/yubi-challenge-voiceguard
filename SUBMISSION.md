**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Srijan Verma
**Institution & Roll Identifier:** Vellore Institute of technology | 23BCE11799
**GitHub Repository Link:** https://github.com/srijan140988/yubi-challenge-voiceguard

## 1. Problem Definition
About 100k autonomous collection calls a day must obey policy (RBI Fair Practices Code, privacy, consent). The auditor must itself be trustworthy: no dropped or double-audited calls, no dependence on delivery order, and no silent PASS on corrupt data.

## 2. Solution Approach
1. Platforms stream call events as JSONL (at-least-once, possibly out of order).
2. Every call gets **PASS / FAIL / UNAUDITABLE**, with each violation's type, severity and triggering `seq`.
3. Compliance reviews FAILs by severity. UNAUDITABLE calls go to re-ingestion.

**Trade-offs**
- **No LLM in the loop:** bit-for-bit reproducible and near-zero cost. Recall on novel phrasing suffers (quantified below).
- **Hybrid detection:** rules give precision and auditability; a learned classifier covers paraphrases.
- **Fail-closed:** integrity problems block a PASS, at the cost of extra review.

## 3. User Interface
CLI plus JSON reports for a dashboard. Reports hold no transcript text; PII is masked to the last 4 digits.

## 4. Architecture & Technical Approach
- **Formulation:** each policy is a past-time temporal property over the ordered trace, checked by one O(n) monitor pass. Examples: *no account info UNTIL verify = pass*; *opt-out ⇒ ≤ k agent turns before end*; *human request ⇒ transfer within k*. Fleet properties (≤ 3 attempts per local day; no call starting after a captured opt-out) are per-customer sorts.
- **Ingestion:** dedupe on `(call_id, seq)`; conflicts resolve to `min(canonical JSON)`, so arrival order never matters.
- **PII:** cards need IIN prefix + Luhn; Aadhaar needs Verhoeff; PAN needs a valid holder-type char. Account numbers match only **salted SHA-256 fingerprints**, so the auditor never holds plaintext.
- **Normalisation:** NFKC, zero-width, homoglyphs, leetspeak, spoken digits and Indian cardinals ("lakh").
- **Classifier:** softmax logistic regression over word and char 3–5-grams (stdlib, seeded SGD); a process pool parallelises calls.

## 5. Invariants & Edge Conditions
Proved by 37 tests, including Hypothesis property tests:
- **Order and duplicate independence:** any shuffle with up to 50% duplication gives an identical report.
- **Exactly-once:** every input call appears exactly once in the output, even with 3× replayed input.
- **Determinism:** 1 worker and N workers give identical output.
- **Fail-closed:** gaps, conflicts, and poison lines produce UNAUDITABLE or FAIL, never a crash or PASS.
- **No PII in reports:** no Luhn- or Verhoeff-valid number appears in any output.
- **Monotonicity:** injecting a leak into a clean call always yields FAIL.
- **Checksums:** Verhoeff catches every single-digit error and adjacent transposition.
- **Edges:** 07:59:59/19:00:00 boundaries, customer timezones, waiver exactly 20%, "settle for X", Luhn-invalid decoys, concurrent calls before an opt-out.

## 6. Empirical Benchmarks
**Environment:** 2 vCPU container, Python 3.13, 3,000 calls per suite (~43k events including 3% duplicates, a full shuffle, and poison lines), seeds 101 and 202.

| Suite | Micro P | Micro R | Call-level F1 |
|---|---|---|---|
| In-distribution (TRAIN phrasing) | 1.000 | 1.000 | 1.000 |
| **Out-of-distribution** (held-out phrasing, Hinglish, homoglyph/leet/zero-width, spoken PII) | **0.989** | **0.897** | **0.956** |

On the OOD suite, checksum- and time-based policies score P = R = 1.0. Remaining weak spots, by recall: COERCIVE 0.48, HANDOFF 0.31, VULNERABLE 0.56 (P 0.62).

Ablation (OOD micro recall): rules only 0.713, model only 0.863, hybrid 0.897.

**Throughput:** 514 calls/s on 1 core and 939 on 2. Per-call latency p50 2.1 ms, p99 11.3 ms. A full day of 100k calls takes about 3.2 min on one core.

## 7. Trade-offs & Scalability Limits
- **At 10×:** in-memory grouping and the fleet pass bottleneck. Fix: partition the stream by `customer_id` hash; every fleet invariant is per-customer, so shards never coordinate. Finalise calls on `call_end` plus a watermark.
- **Recall on novel coercion.** Remediation: a multilingual embedding classifier distilled to keep the CPU budget, plus a human-labelled feedback loop from reviewed FAILs.
- **Caveat:** one author wrote both phrasing banks, so OOD numbers are optimistic.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) for scaffolding, code, and tests; all output reviewed and re-run by me.

1. **Naive Bayes flaw.** The AI proposed Naive Bayes with uniform priors: 990 false COERCIVE flags in-distribution, 1,490 false opt-outs OOD. *Diagnosis:* length bias and no class bias sent short unknown replies ("Fine.", "Haan") to minority classes. *Fix:* logistic regression with a bias term, flagging only if P(OTHER) < 0.5. Precision rose to 0.99.
2. **Wrong test arithmetic:** an AI test claimed 12:30 IST = 07:00 Dubai (it is 11:00). Code was right; test fixed.
3. **Stale variable:** an ingest draft could attach a malformed line to the *previous* line's call_id. Fixed; covered by the fail-closed test.
4. First OOD opt-out recall was 0.000; TRAIN-only synonym augmentation raised it to 0.755.
