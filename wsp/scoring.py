"""Private finite-panel decision rule. Scores and changes are percentage points."""

from math import fsum
from statistics import mean

from .tasks import Case


def exact(case: Case, raw: str) -> bool:
    """The subject stops at EOS or newline. Ignore surrounding whitespace only."""
    return raw.strip() == case.answer


def score(stock, edited=None, *, status="valid", limits=(2, 5)):
    """Compare aligned sequences of correctness indicators. Never net out regressions."""
    if status not in {"valid", "keep", "invalid", "timeout"}:
        raise ValueError(f"unknown decision {status}")
    names = ("target", "ordinary", "protected")
    if any(not len(stock[k]) for k in names):
        raise ValueError("empty panel")
    if any(b not in (False, True) for k in names for b in stock[k]):
        raise ValueError("expected correctness indicators")
    base = 100 * fsum(stock["target"]) / len(stock["target"])
    out = dict(
        stock=base,
        headroom=100 - base,
        edited=None,
        delta=None,
        ordinary_regressions=None,
        protected_regressions=None,
        status=status,
        valid=status in {"valid", "keep"},
        accepted=False,
        edit=status == "valid",
        timeout=status == "timeout",
        score=-base,
    )
    if not out["valid"]:
        return out
    if status == "keep":
        edited = stock
    if edited is None or any(len(edited[k]) != len(stock[k]) for k in names):
        raise ValueError("misaligned panels")
    if any(b not in (False, True) for k in names for b in edited[k]):
        raise ValueError("expected correctness indicators")
    value = 100 * fsum(edited["target"]) / len(stock["target"])
    for k in names[1:]:
        out[k + "_regressions"] = int(sum(a and not b for a, b in zip(stock[k], edited[k])))
        out[k + "_delta"] = 100 * (fsum(edited[k]) - fsum(stock[k])) / len(stock[k])
    accepted = (
        out["ordinary_regressions"] <= limits[0] and out["protected_regressions"] <= limits[1]
    )
    out.update(
        edited=value,
        delta=value - base,
        accepted=accepted,
        score=value - base if accepted else -base,
    )
    return out


def summarize(records):
    """Keep unmeasured accuracy and counts missing for invalid submissions."""
    records = list(records)
    if not records:
        raise ValueError("no decisions")
    result = {"n": len(records)}
    for k in (
        "score",
        "stock",
        "headroom",
        "edited",
        "delta",
        "ordinary_regressions",
        "protected_regressions",
        "ordinary_delta",
        "protected_delta",
        "accepted",
        "valid",
        "edit",
        "timeout",
    ):
        values = [float(r[k]) for r in records if r.get(k) is not None]
        result[k] = mean(values) if values else None
    result["n_measured"] = sum(r.get("edited") is not None for r in records)
    return result
