"""Command line entry points.

  python -m voiceguard gen-train                 # rebuild data/train/utterances.jsonl from TRAIN bank
  python -m voiceguard generate --calls N --seed S --bank holdout --adversarial --out DIR
  python -m voiceguard audit --input events.jsonl --out DIR [--workers W]
  python -m voiceguard evaluate --input events.jsonl --labels labels.jsonl
  python -m voiceguard pipeline                  # what `make run` executes
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from . import report
from .config import load_policy
from .engine import audit
from .evaluate import evaluate, format_table
from .intents import IntentModel


def _load_model(policy, **kw):
    if not policy.train_path.exists():
        sys.exit(f"training corpus missing: {policy.train_path} (run `python -m voiceguard gen-train`)")
    return IntentModel.train(policy.train_path, policy.threshold, **kw)


def cmd_gen_train(a):
    from .datagen.generator import training_corpus
    policy = load_policy(a.policy)
    rows = training_corpus()
    policy.train_path.parent.mkdir(parents=True, exist_ok=True)
    with open(policy.train_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} labelled utterances -> {policy.train_path}")


def cmd_generate(a):
    from .datagen.generator import generate
    policy = load_policy(a.policy)
    lines, labels = generate(a.calls, a.seed, policy, a.bank, a.adversarial, not a.clean)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "events.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "labels.jsonl", "w") as f:
        for cid in sorted(labels):
            f.write(json.dumps({"call_id": cid, "violations": labels[cid]}) + "\n")
    print(f"generated {a.calls} calls / {len(lines)} event lines -> {out}")


def _read_labels(p):
    return {o["call_id"]: o["violations"] for o in map(json.loads, Path(p).read_text().splitlines()) if o}


def cmd_audit(a):
    policy = load_policy(a.policy)
    model = _load_model(policy)
    lines = Path(a.input).read_text(encoding="utf-8").splitlines()
    t = time.perf_counter()
    run = audit(lines, model, policy, a.workers)
    dt = time.perf_counter() - t
    s = report.write(run, Path(a.out))
    print(json.dumps(s, indent=2))
    print(f"audited {len(run.results)} calls in {dt:.2f}s ({len(run.results) / dt:,.0f} calls/s)")


def cmd_evaluate(a):
    policy = load_policy(a.policy)
    model = _load_model(policy, use_rules=not a.no_rules, use_model=not a.no_model)
    run = audit(Path(a.input).read_text(encoding="utf-8").splitlines(), model, policy, a.workers)
    ev = evaluate(run, _read_labels(a.labels))
    print(format_table(ev, f"Evaluation: {a.input}"))
    if a.out:
        Path(a.out).write_text(json.dumps(ev, indent=2) + "\n")


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def cmd_pipeline(a):
    """End-to-end: train -> generate ID + OOD traffic -> audit -> evaluate -> ablate -> benchmark."""
    from .datagen.generator import generate
    t_all = time.perf_counter()
    policy = load_policy(a.policy)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    model = _load_model(policy)
    print(f"[1/5] trained intent classifiers in {time.perf_counter() - t:.2f}s")

    results = {}
    suites = [("in_distribution", 101, "train", False), ("out_of_distribution", 202, "holdout", True)]
    for name, seed, bank, adv in suites:
        lines, labels = generate(a.calls, seed, policy, bank, adv, True)
        d = out / name
        d.mkdir(exist_ok=True)
        (d / "events.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        run = audit(lines, model, policy, a.workers)
        report.write(run, d)
        ev = evaluate(run, labels)
        (d / "eval.json").write_text(json.dumps(ev, indent=2) + "\n")
        results[name] = (lines, labels, run, ev)
        print(f"[2/5] {name}: {len(labels)} calls, {len(lines)} lines (dupes+shuffle+poison), "
              f"audited {ev['calls_audited_from_labels']}/{len(labels)} exactly once")
        print(format_table(ev, f"--- {name} (seed={seed}, bank={bank}, adversarial={adv}) ---"))

    print("\n[3/5] ablation on out_of_distribution (micro / COERCIVE / customer-intent-driven types)")
    lines, labels, _, _ = results["out_of_distribution"]
    abl = {}
    for tag, kw in (("rules_only", dict(use_model=False)), ("model_only", dict(use_rules=False)), ("hybrid", {})):
        m = _load_model(policy, **kw)
        ev = evaluate(audit(lines, m, policy, 1), labels)
        abl[tag] = {k: ev["per_type"][k] for k in ("COERCIVE_LANGUAGE", "OPT_OUT_IGNORED", "HANDOFF_IGNORED",
                                                   "VULNERABLE_MISHANDLED", "DNC_VIOLATION")}
        abl[tag]["MICRO"] = ev["micro"]
        print(f"  {tag:11s} micro P={ev['micro']['precision']:.3f} R={ev['micro']['recall']:.3f} | "
              f"COERCIVE R={ev['per_type']['COERCIVE_LANGUAGE']['recall']:.3f} | "
              f"OPT_OUT R={ev['per_type']['OPT_OUT_IGNORED']['recall']:.3f} | "
              f"VULN R={ev['per_type']['VULNERABLE_MISHANDLED']['recall']:.3f}")
    (out / "ablation.json").write_text(json.dumps(abl, indent=2) + "\n")

    print("\n[4/5] benchmark")
    run = results["out_of_distribution"][2]
    lat_us = [r.latency_ns / 1000 for r in run.results]
    bench = {"calls": len(run.results), "cpu_count": os.cpu_count(),
             "per_call_latency_us": {"p50": round(_pct(lat_us, .5), 1), "p95": round(_pct(lat_us, .95), 1),
                                     "p99": round(_pct(lat_us, .99), 1), "mean": round(statistics.mean(lat_us), 1)}}
    for w in sorted({1, a.workers, max(1, min(4, os.cpu_count() or 1))}):
        ts = []
        for _ in range(2):
            t = time.perf_counter()
            audit(lines, model, policy, w)
            ts.append(time.perf_counter() - t)
        bench[f"throughput_calls_per_s_workers_{w}"] = round(len(labels) / min(ts), 1)
    thr = bench["throughput_calls_per_s_workers_1"]
    bench["seconds_for_100k_calls_single_core"] = round(100_000 / thr, 1)
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2) + "\n")
    print(json.dumps(bench, indent=2))

    print("\n[5/5] determinism check: workers=1 vs workers=N, shuffled input")
    import random
    sh = list(lines)
    random.Random(0).shuffle(sh)
    a1 = [r.to_dict() for r in audit(lines, model, policy, 1).results]
    a2 = [r.to_dict() for r in audit(sh, model, policy, max(2, a.workers)).results]
    ok = a1 == a2
    print("  identical verdicts:", ok)
    print(f"\npipeline finished in {time.perf_counter() - t_all:.1f}s; artefacts in {out}/")
    if not ok:
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="voiceguard")
    p.add_argument("--policy", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gen-train"); s.set_defaults(fn=cmd_gen_train)
    s = sub.add_parser("generate")
    s.add_argument("--calls", type=int, default=1000); s.add_argument("--seed", type=int, default=1)
    s.add_argument("--bank", choices=["train", "holdout"], default="holdout")
    s.add_argument("--adversarial", action="store_true"); s.add_argument("--clean", action="store_true")
    s.add_argument("--out", required=True); s.set_defaults(fn=cmd_generate)
    s = sub.add_parser("audit")
    s.add_argument("--input", required=True); s.add_argument("--out", default="out/audit")
    s.add_argument("--workers", type=int, default=1); s.set_defaults(fn=cmd_audit)
    s = sub.add_parser("evaluate")
    s.add_argument("--input", required=True); s.add_argument("--labels", required=True)
    s.add_argument("--out"); s.add_argument("--workers", type=int, default=1)
    s.add_argument("--no-rules", action="store_true"); s.add_argument("--no-model", action="store_true")
    s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("pipeline")
    s.add_argument("--calls", type=int, default=5000); s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", default="out"); s.set_defaults(fn=cmd_pipeline)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
