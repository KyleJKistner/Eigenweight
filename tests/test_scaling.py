from dataclasses import replace

import numpy as np
import pytest
from test_units import bank

from wsp import scaling, zoo
from wsp.scaling import Job, explained, gain, load, plan, reference, run, slope, twin, yardstick
from wsp.units import Codec, View


def test_plan_names_are_unique_and_twins_differ_only_in_control():
    arms = [
        "base",
        "size",
        "data",
        "rate",
        "seeds",
        "focus",
        "layout",
        "basis",
        "token",
        "common",
        "coords",
    ]
    arms += ["context", "checkpoints", "families"]
    jobs = plan(arms)
    names = [j.name for j in jobs]
    assert len(set(names)) == len(names) > 40
    by_name = {j.name: j for j in jobs}
    for job in jobs:
        stem, _, control = job.name.partition("+")
        if control:
            real = by_name[stem]
            assert job.codec.control == control and real.codec.control == "real"
            assert (
                replace(job, name=stem, codec=real.codec, size=real.size, steps=real.steps) == real
            )
            small = (job.size, job.steps) == ("xs", 6000)
            # Only scrambles that leave nothing but marginals may run small. Overlapping
            # vocabulary axes are structure, so a noise twin is as large as its run.
            light = control in ("coord", "mix") or job.view.basis == "raw"
            assert small == light or stem == "base"
            assert control != "noise" or (job.view.basis == "common" and not small)
    assert all(
        len(j.repos) == n for j in plan(["checkpoints"]) for n in [int(j.name.split("-")[-1])]
    )
    assert not any((set(scaling.NEW) | set(j.family)) & set(j.repos) for j in jobs)
    assert all(j.family == zoo.KIN for j in plan(["token", "common"]))
    every = {j.name for j in plan(["common"])}
    assert all(f"{n}+noise" in every for n in every if n.startswith("common-") and "+" not in n)
    with pytest.raises(ValueError, match="unknown arms"):
        plan(["size", "luck"])
    with pytest.raises(ValueError, match="group counts"):
        Job("x", groups=10, pool=5)
    with pytest.raises(ValueError, match="loss positions"):
        Job("x", score="read")
    assert {(j.seed, j.score) for j in plan(["focus"])} == {(3, "write"), (4, "write")}


def result(write, control="real", m=4, g=8, read=0.0):
    job = dict(view=dict(group=g, coords=m), codec=dict(units=1, control=control))
    cost = np.asarray(write, float).reshape(-1, 1)
    return dict(job=job, arrays=dict(new_write=cost, new_read=cost * 0 + read))


def test_gain_pairs_each_group_with_itself():
    rng = np.random.default_rng(0)
    cost = rng.normal(10, 3, (50, 8))  # bits each write vector costs the real reader
    real = result(cost)
    # Under the pair control sequence j carries the write vector of unit j + 4.
    pair = result(np.roll(cost + 2.0, -4, axis=1), "pair")
    mean, low, high = gain(real, pair, "new")
    assert mean == pytest.approx(0.5) and low == pytest.approx(0.5) and high == pytest.approx(0.5)
    coord = result(cost + rng.normal(1.0, 0.5, cost.shape), "coord", read=3.0)
    mean, low, high = gain(real, coord, "new")
    assert low < mean < high and mean == pytest.approx(0.25, abs=0.03)
    assert gain(real, coord, "new", "read")[0] == pytest.approx(0.75)


def test_reference_needs_a_matched_twin_wherever_the_twin_learns():
    def made(name, control, size="s", basis="raw", groups=100):
        job = dict(
            name=name,
            repos=["a"],
            size=size,
            groups=groups,
            seed=0,
            family=["f"],
            view=dict(basis=basis, coords=4, group=8),
            codec=dict(units=1, control=control),
        )
        return dict(job=job)

    runs = {
        r["job"]["name"]: r
        for r in (
            made("raw", "real", "xs"),
            made("raw+pair", "pair"),
            made("named", "real", "xs", "common"),
            made("named+pair", "pair", "s", "common"),
            made("named+noise", "noise", "s", "common"),
            made("named+mix", "mix", "xxs", "common"),
            made("less", "real", "s", "common", groups=50),
            made("big", "real", "s", "common"),
        )
    }
    # A raw pair twin sits at the marginal at every size, and so does any mix twin.
    assert reference(runs, runs["raw"], "pair")["job"]["name"] == "raw+pair"
    assert reference(runs, runs["named"], "mix")["job"]["name"] == "named+mix"
    # On shared axes the pair and noise twins learn, so size and data must match.
    assert reference(runs, runs["named"], "pair") is None
    assert reference(runs, runs["named"], "noise") is None
    assert reference(runs, runs["less"], "noise") is None
    assert reference(runs, runs["big"], "pair")["job"]["name"] == "named+pair"
    assert reference(runs, runs["big"], "noise")["job"]["name"] == "named+noise"


def test_explained_share_resamples_whole_groups():
    rng = np.random.default_rng(1)
    power = rng.uniform(1, 2, 160)
    arrays = dict(new_err=0.9 * power, new_power=power)
    value, low, high = explained(dict(job=dict(view=dict(group=8)), arrays=arrays), "new")
    assert value == pytest.approx(0.1) and low == pytest.approx(0.1) and high == pytest.approx(0.1)


def coupled(groups, coupling, seed=0, m=24):
    """Units whose write coordinates follow their read coordinates with a set correlation."""
    rng = np.random.default_rng(seed)
    c = np.broadcast_to(np.asarray(coupling, float), (groups, 8))[..., None]
    zin = rng.normal(size=(groups, 8, m))
    zout = c * zin + np.sqrt(1 - c**2) * rng.normal(size=(groups, 8, m))
    return dict(
        zin=zin.astype(np.float16),
        zout=zout.astype(np.float16),
        width=np.full(groups, 128, np.int32),
        depth=np.zeros(groups, np.float32),
    )


def test_yardstick_separates_a_shared_coupling_from_one_read_in_context():
    codec = Codec()
    same = yardstick(coupled(200, -0.8), coupled(50, -0.8, seed=1), codec)
    assert same["prior"] == pytest.approx(same["context"], abs=0.02) and 0.5 < same["prior"] < 0.74
    signs = lambda n, seed: np.random.default_rng(seed).choice([-0.8, 0.8], (n, 8))
    mixed = yardstick(coupled(200, signs(200, 2)), coupled(50, signs(50, 3), seed=1), codec)
    # With the sign unknown in advance, most of the saving comes from the unit's own pairs.
    assert mixed["prior"] < 0.3 and 0.55 < mixed["context"] < same["context"]
    assert mixed["by_coordinate"][0] < 0.35 and mixed["by_coordinate"][-1] > 0.55
    assert abs(yardstick(coupled(200, 0.0), coupled(50, 0.0, seed=1), codec)["context"]) < 0.01


def test_slope_recovers_a_power_law():
    x = np.array([1e3, 1e4, 1e5, 1e6])
    exponent, error, scale = slope(x, 3.0 * x**0.25)
    assert exponent == pytest.approx(0.25) and scale == pytest.approx(3.0) and error < 1e-6
    noisy, error, _ = slope(x, 3.0 * x**0.25 * np.array([1.1, 0.9, 1.05, 0.97]))
    assert abs(noisy - 0.25) < 3 * error


def test_run_trains_scores_and_resumes(tmp_path, monkeypatch):
    repos = ("train/a", "train/b", "new/c", "family/d")
    bank(tmp_path, repos, hidden=800)
    (tmp_path / "zoo").mkdir()
    (tmp_path / "units").rename(tmp_path / "zoo" / "units")
    monkeypatch.setattr(scaling, "NEW", repos[2:3])
    monkeypatch.setattr(scaling, "FAMILIES", repos[3:])
    monkeypatch.setattr(scaling, "PANEL", 8)
    job = Job(
        "tiny", repos[:2], 150, size="xs", view=View(coords=8), steps=300, lr=2e-3, family=repos[3:]
    )
    real = run(job, tmp_path)
    pair = run(twin(job), tmp_path)
    assert real["sequences"] == 1200 and real["positions"] == Codec().length(8)
    assert set(real["tiers"]) == {"seen", "new", "family", "val"}
    assert [r["step"] for r in real["history"]] == [250, 300]
    assert {"train", "val", "write", "read", "r2"} <= set(real["history"][-1])
    assert len((tmp_path / "runs" / "tiny.jsonl").read_text().splitlines()) == 2
    # The fixture plants the same read-write coupling in every checkpoint.
    results = load(tmp_path)
    for tier in ("seen", "new", "family"):
        low = gain(results["tiny"], results["tiny+pair"], tier)[1]
        assert low > 0.05 and real["tiers"][tier]["r2"] > pair["tiers"][tier]["r2"] + 0.1
    # A random direction has no coupling to read, and the same units fill its panels.
    fog = run(twin(job, "noise"), tmp_path)
    results = load(tmp_path)
    assert gain(results["tiny"], results["tiny+noise"], "new")[1] > 0.05
    assert abs(fog["tiers"]["new"]["r2"]) < 0.05
    assert np.array_equal(
        results["tiny"]["arrays"]["new_group"], results["tiny+noise"]["arrays"]["new_group"]
    )
    marker = tmp_path / "runs" / "tiny.json"
    stamp = marker.stat().st_mtime_ns
    again = run(job, tmp_path)  # read back from disk without training
    assert again["tiers"] == real["tiers"] and again["history"] == real["history"]
    assert marker.stat().st_mtime_ns == stamp
