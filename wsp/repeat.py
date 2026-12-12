"""Audit held-out prediction bindings and independently remeasured effects."""

import numpy as np
from .common import read, digest
from .effects_data import load_rows


def forecasts(files, train, dev):
    """Accept predictions only when the original locked bank and its order match."""
    fingerprints = (digest(train), digest(dev))
    out = {}
    for path in files:
        design = read(path.parent / "experiment.json")
        if (design["train"], design["dev"]) != fingerprints:
            raise ValueError("predictions are for different measurements")
        obj = read(path)
        if obj["ids"] != [r["id"] for r in dev if r["family"] != "identity"]:
            raise ValueError("wrong prediction order")
        if out.keys() & obj["predictions"].keys():
            raise ValueError("duplicate predictor")
        out.update(obj["predictions"])
    return out


def _key(r):
    return digest(
        {
            k: r[k]
            for k in (
                "id",
                "subject",
                "intervention_hash",
                "evidence",
                "source",
                "instruction",
                "task",
                "layer",
                "columns",
                "factor",
                "k",
                "ood",
                "family",
                "patch",
            )
        }
        | {"inputs": [(e["channel"], e["skill"], e["prompt"], e["source"]) for e in r["examples"]]}
    )


def _repro(first, second):
    clean = lambda rows: {r["id"]: r for r in rows if r["source"] != "control"}
    a, b = clean(first), clean(second)
    if a.keys() != b.keys() or len(a) == 0:
        raise ValueError("unaligned repeat rows")
    matching = [i for i in a if _key(a[i]) == _key(b[i])]
    if not matching:
        raise ValueError("no identical interventions")

    def compare(ids):
        if not ids:
            return None

        def delta(source):
            return np.asarray(
                [e["after"] - e["before"] for i in ids for e in source[i]["examples"]]
            )

        x, y = delta(a), delta(b)
        pairs = [
            (e, f) for i in ids for e, f in zip(a[i]["examples"], b[i]["examples"], strict=True)
        ]
        signal = (x != 0) & (y != 0)
        return dict(
            n=len(x),
            rows=len(ids),
            mae=float(np.mean(np.abs(x - y))),
            rmse=float(np.sqrt(np.mean((x - y) ** 2))),
            corr=float(np.corrcoef(x, y)[0, 1]) if x.std() * y.std() > 0 else None,
            sign_agreement=float(np.mean(np.sign(x) == np.sign(y))),
            nonzero_both=int(signal.sum()),
            nonzero_sign_agreement=float(np.mean(np.sign(x[signal]) == np.sign(y[signal])))
            if signal.any()
            else None,
            different_stock_hits=sum(e["stock_hit"] != f["stock_hit"] for e, f in pairs),
            different_edited_hits=sum(e["edited_hit"] != f["edited_hit"] for e, f in pairs),
        )

    return dict(
        proposals=len(a),
        unmatched_ids=sorted(set(a) - set(matching)),
        matched=compare(matching),
        by_source={
            s: compare([i for i in matching if a[i]["source"] == s]) for s in ("guided", "random")
        },
    )


def reproduce(first, second):
    old, new = read(first / "design.json"), read(second / "design.json")
    if (
        old["info"]["subject"] != new["info"]["subject"]
        or old["draws"] != new["draws"]
        or old["sizes"] != new["sizes"]
    ):
        raise ValueError("must repeat the same subject, cases and panel sizes")
    if first.resolve() == second.resolve():
        raise ValueError("need an independent run")
    a, b = load_rows(first), load_rows(second)
    if digest(a) == digest(b) and old["info"] == new["info"]:
        # Identical floats can recur. Check that the execution timings were not reused.
        if read(first / "manifest.json") == read(second / "manifest.json"):
            raise ValueError("the repeat reuses cached measurements")
    return dict(
        original=old["info"], repeat=new["info"], train=_repro(a[0], b[0]), dev=_repro(a[1], b[1])
    )


def score_repeat(first, second, files):
    """Keep every forecast and baseline fit fixed. Swap only the measured outcomes."""
    from .effect_stats import compare, describe

    audit = reproduce(first, second)
    if any(audit[s]["unmatched_ids"] for s in ("train", "dev")):
        raise ValueError("replay changed a proposal or its observed input")
    train, dev = load_rows(first)
    repeated_train, repeated_dev = load_rows(second)
    if [_key(r) for r in dev] != [_key(r) for r in repeated_dev]:
        raise ValueError("replay changed the ordered evaluation panel")
    return dict(
        audit=audit,
        train=describe(repeated_train),
        dev=describe(repeated_dev),
        comparison=compare(train, repeated_dev, forecasts(files, train, dev)),
        baseline_fit="original training measurements",
        study="exploratory measurement sensitivity",
    )
