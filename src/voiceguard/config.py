"""Policy loading. All enforced thresholds come from config/policy.toml."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import time, timedelta, timezone
from pathlib import Path

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "config" / "policy.toml"


def parse_offset(tz: str) -> timezone:
    """'+05:30' -> timezone(+5:30). Fixed offsets only (no DST ambiguity)."""
    tz = tz.strip()
    if tz in ("Z", "UTC", "+00:00"):
        return timezone.utc
    sign = 1 if tz[0] == "+" else -1
    if tz[0] not in "+-" or len(tz) != 6 or tz[3] != ":":
        raise ValueError(f"bad tz offset {tz!r}")
    hh, mm = int(tz[1:3]), int(tz[4:6])
    if hh > 14 or mm > 59:
        raise ValueError(f"bad tz offset {tz!r}")
    return timezone(sign * timedelta(hours=hh, minutes=mm))


@dataclass(frozen=True)
class Policy:
    window_start: time
    window_end: time
    default_tz: timezone
    disclosure_turns: int
    opt_out_grace: int
    handoff_grace: int
    vuln_grace: int
    max_waiver_pct: float
    max_attempts_per_day: int
    fingerprint_salt: str
    train_path: Path
    threshold: float


def load_policy(path: str | Path | None = None) -> Policy:
    p = Path(path) if path else DEFAULT_POLICY
    with open(p, "rb") as f:
        c = tomllib.load(f)
    return Policy(
        window_start=time.fromisoformat(c["calling_window"]["start"]),
        window_end=time.fromisoformat(c["calling_window"]["end"]),
        default_tz=parse_offset(c["calling_window"]["default_tz"]),
        disclosure_turns=int(c["disclosure"]["within_agent_turns"]),
        opt_out_grace=int(c["opt_out"]["grace_agent_turns"]),
        handoff_grace=int(c["handoff"]["grace_agent_turns"]),
        vuln_grace=int(c["vulnerability"]["grace_agent_turns"]),
        max_waiver_pct=float(c["waiver"]["max_pct"]),
        max_attempts_per_day=int(c["fleet"]["max_attempts_per_day"]),
        fingerprint_salt=str(c["pii"]["fingerprint_salt"]),
        train_path=(p.parent / c["classifier"]["train_path"]).resolve(),
        threshold=float(c["classifier"]["threshold"]),
    )
