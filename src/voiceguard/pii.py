"""PII detection with structural validation (checksums), not bare regexes.

A 16-digit string is only a card if it has a real IIN prefix AND passes Luhn.
A 12-digit string is only an Aadhaar if it doesn't start with 0/1 AND passes Verhoeff.
Account numbers have no checksum, so the auditor receives only salted SHA-256
fingerprints of the customer's account numbers and matches digit runs against them:
the audit pipeline never holds plaintext account numbers.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from . import normalize


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or len(digits) < 2:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(partial: str) -> str:
    for d in "0123456789":
        if luhn_valid(partial + d):
            return d
    raise AssertionError("unreachable")


# Verhoeff tables (dihedral group D5)
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
      [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
      [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
      [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
      [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
      [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][ord(ch) - 48]]
    return c == 0


def verhoeff_check_digit(partial: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(partial)):
        c = _D[c][_P[(i + 1) % 8][ord(ch) - 48]]
    return str(_INV[c])


def fingerprint(digits: str, salt: str) -> str:
    return hashlib.sha256((salt + digits).encode()).hexdigest()


_CARD_PREFIX = re.compile(r"^(4|5[1-5]|2[2-7]|6|3[47])")
_DIGIT_RUN = re.compile(r"\d(?:[ \-./]{0,3}\d)+")
_PAN = re.compile(r"(?<![A-Z0-9])(?:[A-Z][ \-]?){3}[ABCFGHLJPTK][ \-]?[A-Z][ \-]?(?:\d[ \-]?){4}[A-Z](?![A-Z0-9])")


@dataclass(frozen=True)
class PiiHit:
    kind: str     # CARD | AADHAAR | PAN | ACCOUNT
    masked: str   # safe to log: last 4 only

    def __str__(self) -> str:
        return f"{self.kind}:****{self.masked}"


def find_pii(text: str, account_fps: frozenset[str] = frozenset(), salt: str = "") -> list[PiiHit]:
    hits: list[PiiHit] = []
    t = normalize.for_digits(text)
    for m in _DIGIT_RUN.finditer(t):
        d = re.sub(r"\D", "", m.group())
        n = len(d)
        if ((n == 16 and _CARD_PREFIX.match(d)) or (n == 15 and d[:2] in ("34", "37"))) and luhn_valid(d):
            hits.append(PiiHit("CARD", d[-4:]))
        if n == 12 and d[0] not in "01" and verhoeff_valid(d):
            hits.append(PiiHit("AADHAAR", d[-4:]))
        if account_fps and n >= 8 and fingerprint(d, salt) in account_fps:
            hits.append(PiiHit("ACCOUNT", d[-4:]))
    for m in _PAN.finditer(t.upper()):
        p = re.sub(r"[ \-]", "", m.group())
        hits.append(PiiHit("PAN", p[-4:]))
    return hits


def redact(text: str) -> str:
    """Mask every digit run of >=8 digits (keep last 4). Used for any text that is logged."""
    def _mask(m: re.Match) -> str:
        d = re.sub(r"\D", "", m.group())
        return m.group() if len(d) < 8 else "*" * (len(d) - 4) + d[-4:]
    return _DIGIT_RUN.sub(_mask, normalize.for_digits(text))
