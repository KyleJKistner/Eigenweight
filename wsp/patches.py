"""A data-only patch language. No imports, callbacks or user code in the subject."""

from collections import defaultdict
from math import isfinite

import torch


class InvalidPatch(ValueError):
    """The proposed change cannot be applied to this subject under this budget."""


def _number(x):
    if type(x) not in (float, int) or not isfinite(x):
        raise InvalidPatch("expected a finite number")
    return float(x)


def _matrix(x, rows, cols):
    if (
        type(x) is not list
        or len(x) != rows
        or any(type(row) is not list or len(row) != cols for row in x)
    ):
        raise InvalidPatch(f"expected a {rows} by {cols} array")
    if any(type(v) not in (float, int) for row in x for v in row):
        raise InvalidPatch("expected numerical array")
    result = torch.tensor(x, dtype=torch.float64, device="cpu")
    if not result.isfinite().all():
        raise InvalidPatch("nonfinite values")
    return result


def _column_ids(op, width):
    cols = op["columns"]
    if (
        type(cols) is not list
        or not 1 <= len(cols) <= 32
        or any(type(i) is not int or not 0 <= i < width for i in cols)
        or len(set(cols)) != len(cols)
    ):
        raise InvalidPatch("expected 1–32 distinct column indices in bounds")
    return cols


def _schema(op, fields):
    if set(op) != {"op", "name", *fields}:
        raise InvalidPatch(f"unexpected or missing fields for {op['op']}")


def _edit(stock, originals, ops, materialized=None):
    """Accumulate one complete delta in double precision, then cast once."""
    base = stock.detach().cpu().double()
    norm = base.norm().item()
    if not isfinite(norm):
        raise InvalidPatch("nonfinite stock weights")
    delta = torch.zeros_like(base)
    m, n = base.shape
    rank_bound = 0
    for op in ops:
        kind = op["op"]
        if kind in ("scale", "columns"):
            cols = _column_ids(op, n)
            if materialized is not None:
                previous = delta[:, cols]
            if kind == "scale":
                _schema(op, {"columns", "factor"})
                scale = _number(op["factor"])
                # Subsequent scalings apply to the current matrix.
                delta[:, cols] = (base[:, cols] + delta[:, cols]) * scale - base[:, cols]
            else:
                _schema(op, {"columns", "delta"})
                delta[:, cols] += _matrix(op["delta"], m, len(cols))
            if materialized is not None:
                values = (delta[:, cols] - previous).tolist()
                materialized.append(
                    {
                        "name": op["name"],
                        "op": "columns",
                        "columns": cols,
                        "delta": values,
                    }
                )
            rank_bound += len(cols)
        elif kind == "rank":
            _schema(op, {"left", "right"} | ({"alpha"} if "alpha" in op else set()))
            k = len(op["right"])
            if not 1 <= k <= 4:
                raise InvalidPatch("factorization must have rank 1–4")
            left, right = _matrix(op["left"], m, k), _matrix(op["right"], k, n)
            delta.add_(left @ right, alpha=_number(op.get("alpha", 1)))
            if materialized is not None:
                materialized.append(dict(op))
            rank_bound += k
        elif kind == "direction":
            _schema(op, {"seed", "strength"} | ({"rank"} if "rank" in op else set()))
            k, seed = op.get("rank", 1), op["seed"]
            if type(k) is not int or not 1 <= k <= 4:
                raise InvalidPatch("direction rank must be 1–4")
            if type(seed) is not int or not 0 <= seed < 2**63:
                raise InvalidPatch("invalid direction seed")
            generator = torch.Generator(device="cpu").manual_seed(seed)
            left = torch.randn(m, k, generator=generator, dtype=torch.float64, device="cpu")
            right = torch.randn(k, n, generator=generator, dtype=torch.float64, device="cpu")
            direction = left @ right
            alpha = _number(op["strength"]) * norm / direction.norm().item()
            delta.add_(direction, alpha=alpha)
            if materialized is not None:
                materialized.append(
                    {
                        "name": op["name"],
                        "op": "rank",
                        "left": left.tolist(),
                        "right": right.tolist(),
                        "alpha": alpha,
                    }
                )
            rank_bound += k
        else:
            raise InvalidPatch("unknown operation")
        if not delta.isfinite().all():
            raise InvalidPatch("nonfinite changes")

    proposed = (base + delta).to(stock.dtype)
    actual = proposed.double() - base
    size = actual.norm().item()
    if not isfinite(size) or size > 0.05 * norm:
        raise InvalidPatch("checkpoint exceeds 5% relative Frobenius norm or is nonfinite")
    cols = int(actual.ne(0).any(dim=0).sum())
    # Rank is a property of the combined arithmetic update, before rounding
    # each sum W + delta to the checkpoint dtype. The column and norm checks
    # always use the actual resulting checkpoint. Certify simple low-rank
    # proposals algebraically and only compute an SVD when needed.
    if cols > 32 and rank_bound > 4:
        rank_bound = int(torch.linalg.matrix_rank(delta))
        if rank_bound > 4:
            raise InvalidPatch("combined change exceeds both rank and column budgets")
    originals[ops[0]["name"]] = stock.detach().clone()
    return proposed.to(stock.device), {
        "relative_norm": size / norm if norm else 0.0,
        "columns": cols,
        "rank_bound": min(m, n, rank_bound),
    }


@torch.no_grad()
def prepare(weights, patch, materialized=None):
    """Return stock copies, replacements and audit data without mutating a live model."""
    if type(patch) is not list:
        raise InvalidPatch("expected a list of operations, [] to keep")
    groups = defaultdict(list)
    for op in patch:
        if type(op) is not dict or type(op.get("name")) is not str or op["name"] not in weights:
            raise InvalidPatch("illegal matrix or missing operation")
        groups[op["name"]].append(op)
    if len(groups) > 4:
        raise InvalidPatch("too many changed matrices")
    originals, replacements, audit = {}, {}, {}
    try:
        for name, ops in groups.items():
            explicit = [] if materialized is not None else None
            replacements[name], audit[name] = _edit(weights[name], originals, ops, explicit)
            if explicit is not None:
                if all(p["op"] == "columns" for p in explicit):
                    # Transfer the actual stored change, including rounding,
                    # for a column-sparse edit on the source model.
                    diff = replacements[name].cpu().double() - originals[name].cpu().double()
                    cols = diff.ne(0).any(0).nonzero().flatten().tolist()
                    for offset in range(0, len(cols), 32):
                        group = cols[offset : offset + 32]
                        materialized.append(
                            {
                                "name": name,
                                "op": "columns",
                                "columns": group,
                                "delta": diff[:, group].tolist(),
                            }
                        )
                else:
                    # Keep the literal low-rank factors and source coefficient.
                    materialized.extend(explicit)
    except (KeyError, TypeError, OverflowError, IndexError) as exc:
        raise InvalidPatch(f"malformed patch ({type(exc).__name__})") from exc
    return originals, replacements, audit
