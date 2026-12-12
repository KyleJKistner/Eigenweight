"""No network or accelerator required."""

import json

import numpy as np
import pytest

from wsp.effect_stats import BASELINES, compare, describe


def fixture(split, n=4):
    rows = []
    for i in range(n):
        req = f"{split}-{i}"
        for j, family in enumerate(("single", "group", "identity")):
            factor = (0.0, 0.625 if split == "dev" else 0.5, 1.0)[j]
            d = (i + 1) * (j + 1) if j != 2 else 0
            examples = []
            for k, effect in enumerate((d, -d, 2 * d)):
                examples.append(
                    dict(
                        prompt=f"Prompt {req}/{k}",
                        source=f"{req}/source/{k}",
                        channel="target" if k < 2 else "protected",
                        skill="carry" if k < 2 else "nocarry",
                        before=5.0,
                        after=5.0 + effect,
                        repeat_before=6.0,
                        repeat_after=6.0 + effect,
                        stock_hit=k != 0,
                        edited_hit=(k != 1 if j < 2 else k != 0),
                    )
                )
            rows.append(
                dict(
                    id=req + f"-{j}",
                    request_id=req,
                    split=split,
                    task="carry",
                    intervention_hash=f"{req}-{j}" if j < 2 else "identity",
                    family=family,
                    source=("guided", "random", "control")[j],
                    factor=factor,
                    k=(1, 4, 0)[j],
                    layer=i,
                    ood=split == "dev" and j == 1,
                    examples=examples,
                    evidence={}
                    if j == 2
                    else dict(gate=[i, -2 * i], down_gram=[] if j == 0 else [-2.0]),
                )
            )
    return rows


def predictions(dev):
    return [[e["after"] - e["before"] for e in r["examples"]] for r in dev]


def test_census_and_flips():
    dev = fixture("dev", 1)
    a = describe(dev)
    assert a["rows"] == 2 and a["identity_rows"] == 1
    assert a["clusters"] == a["requests"] == 1
    assert a["identity"]["absolute"]["max"] == 0
    assert a["overall"]["signed"]["mean"] == 1.0
    assert a["by_skill"]["carry"]["signed"]["mean"] == 0.0
    assert a["overall"]["absolute"]["mean"] == 2.0
    assert a["overall"]["repeat"]["exact_fraction"] == 1.0
    assert a["overall"]["repeat"]["before_mae"] == 1.0
    assert a["overall"]["repeat"]["error"]["max"] == 0.0
    assert a["overall"]["flips"]["gains"] == a["overall"]["flips"]["regressions"] == 2
    assert a["overall"]["flips"]["unchanged_correct"] == 2
    assert a["overall"]["flips"]["rate"] == pytest.approx(2 / 3)
    assert a["noise_floor"] == {"p95_abs": 0.0, "above_fraction": 1.0}
    # Large null drift can influence diagnostics but cannot enter prediction metrics.
    dev[-1]["examples"][0]["after"] += 50.0
    b = describe(dev)
    assert b["overall"] == a["overall"] and b["noise_floor"]["above_fraction"] == 0.0
    assert describe([dev[-1]])["overall"] is None


def test_estimates_truth_zero_and_aggregate():
    tr, dev = fixture("train"), fixture("dev")
    p = predictions(dev)
    supplied = {"real": p, "shuffled": np.zeros((8, 3))}
    result = compare(tr, dev, supplied, draws=500, seed=43)
    json.dumps(result, allow_nan=False)
    assert result == compare(tr, dev, supplied, draws=500, seed=43)
    m = result["metrics"]
    assert set(m) == {"real", "shuffled", *BASELINES}
    assert m["real"]["per_example"]["mae"] == m["real"]["skill_means"]["rmse"] == 0.0
    assert m["real"]["per_example"]["n"] == 24
    assert m["real"]["skill_means"]["n"] == 16
    assert m["zero"]["by_skill"]["carry"]["mae"] > 0
    assert m["zero"]["skill_means_by_skill"]["carry"]["mae"] == 0
    assert m["zero"]["per_example"]["correlation"] is None
    gains = result["paired"]["real"]
    assert gains["zero"]["per_example"]["mae"]["gain"] == m["zero"]["per_example"]["mae"]
    assert gains["shuffled"]["skill_means"]["rmse"]["ci95"] is None
    assert result["transfer"]["heldout_strength"]["rows"] == 4
    assert result["transfer"]["in_distribution"]["rows"] == 4
    assert result["transfer"]["flagged_strength_also_in_training"] == 0
    assert result["transfer"]["unseen_factors"] == [0.625]
    assert result["requests"] == result["clusters"] == 4


def test_identity_and_leakage():
    tr, dev = fixture("train"), fixture("dev")
    baseline = compare(tr, dev, {})
    for r in tr + dev:
        r["post_action_label"] = 9999
        for e in r["examples"]:
            e["repeat_after"] += 5000
            e["stock_hit"] = not e["stock_hit"]
            if r["family"] == "identity":
                e["after"] += 1e5
    other = compare(tr, dev, {})
    assert baseline["metrics"] == other["metrics"]
    # Training mean must depend on training examples only.
    forecast = baseline["metrics"]["train_mean"]["per_example"]
    assert forecast["bias"] == 0.0
    for r in dev:
        for e in r["examples"]:
            e["after"] += 10.0
    shifted = compare(tr, dev, {})
    assert shifted["metrics"]["train_mean"]["per_example"]["bias"] == -10.0


def test_dependent_rows_do_not_inflate_sample_size():
    tr, dev = fixture("train"), fixture("dev", 3)
    dev[3]["intervention_hash"] = dev[0]["intervention_hash"]
    result = compare(tr, dev, {"real": predictions(dev)})
    assert result["clusters"] == 2
    dev[6]["examples"][0]["source"] = dev[0]["examples"][0]["source"]
    result = compare(tr, dev, {"real": predictions(dev)})
    assert result["clusters"] == 1 and result["bootstrap_draws"] == 0
    assert result["paired"]["real"]["zero"]["per_example"]["rmse"]["ci95"] is None


@pytest.mark.parametrize(
    "key", ["request_id", "id", "intervention_hash", "source", "prompt", "columns"]
)
def test_disjointness(key):
    tr, dev = fixture("train"), fixture("dev")
    if key == "columns":
        tr[0][key] = dev[0][key] = [4]
    elif key in ("source", "prompt"):
        dev[0]["examples"][0][key] = tr[0]["examples"][0][key]
    else:
        dev[0][key] = tr[0][key]
    with pytest.raises(ValueError, match="overlap"):
        compare(tr, dev, {})


def test_bad_layout_forecasts_and_labels():
    tr, dev = fixture("train"), fixture("dev")
    with pytest.raises(ValueError):
        compare(dev, tr, {})
    with pytest.raises(ValueError):
        compare(tr, dev, {"zero": predictions(dev)})
    with pytest.raises(ValueError):
        compare(tr, dev, {"real": [[1]]})
    with pytest.raises(ValueError):
        compare(tr, dev, {"real": np.full((8, 3), np.nan)})
    tr[0]["ood"] = True
    with pytest.raises(ValueError):
        compare(tr, dev, {})
    dev[0]["examples"][0]["before"] = float("nan")
    with pytest.raises(ValueError):
        describe(dev)
    dev[0]["examples"].pop(0)
    with pytest.raises(ValueError):
        describe(dev)
