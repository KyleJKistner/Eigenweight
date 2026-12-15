"""Sweeps for the weight-model dry run: a resumable local runner, paired gains and fits.

Every arm is a real training run. Its control is the same run on scrambled pairings, so
the reported gain is information the reader extracted from the weights, in bits.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .common import digest, read, seedof, write
from .units import CONTROLS, WIDTHS, WRITE, Codec, View, draw, partition, quantize, render
from .zoo import EXTRA, FAMILIES, KIN, NEW, SEEN, Bank

SIZES = dict(
    xxs=(16, 2, 2), xs=(32, 2, 2), s=(64, 2, 4), m=(64, 4, 4), l=(128, 4, 4), xl=(192, 6, 6)
)
RATES = dict(xxs=5e-4, xs=5e-4, s=5e-4, m=5e-4, l=3e-4, xl=2e-4)
PANEL = 256  # groups per evaluation tier
PATIENCE = 16  # evaluations. Long, because a reader can sit on a plateau before it improves.
TIERS = ("seen", "new", "family")


@dataclass(frozen=True)
class Job:
    name: str
    repos: tuple = SEEN  # training checkpoints
    groups: int = 26000  # training groups, eight units each
    pool: int = 0  # groups drawn before keeping the first `groups`, so smaller sets nest
    size: str = "s"
    view: View = View()
    codec: Codec = Codec(layout="interleaved")
    steps: int = 16000
    batch: int = 64
    lr: float = 0.0  # zero selects the default for the size
    seed: int = 0
    family: tuple = FAMILIES  # held-out recipes. A token view needs ones sharing the vocabulary.
    score: str = "all"  # positions that carry training loss: all of them, or write coordinates

    def __post_init__(self):
        if self.size not in SIZES or self.groups < 1 or 0 < self.pool < self.groups:
            raise ValueError("unknown size or inconsistent group counts")
        if self.score not in ("all", "write"):
            raise ValueError("unknown loss positions")


def available(bank, repos, view, split):
    return sum(
        len(partition(bank, r, layer)[split]) // view.group
        for r in repos
        for layer in bank.layers(r)
    )


def cached(bank, cache, repos, groups, view, split, balance=False, noise=False):
    """Draws are deterministic. Keep them on disk so parallel workers share one copy."""
    key = [repos, groups, view, split, balance] + ["noise"] * noise
    path = Path(cache) / f"{digest(key)[:24]}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = draw(bank, repos, groups, view, split, balance=balance, noise=noise)
        tmp = path.with_suffix(f".{seedof(time.time_ns()) % 10**9}.tmp.npz")
        np.savez(tmp, **data)
        tmp.replace(path)
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def panels(bank, cache, job):
    """Training tokens, a validation panel and three tiers of held-out units."""
    view, noise = job.view, job.codec.control == "noise"  # the one control applied before the view
    count = lambda split, most: min(most, available(bank, job.repos, view, split))
    train = cached(bank, cache, job.repos, job.pool or job.groups, view, "train", False, noise)
    train = {k: v[: job.groups] for k, v in train.items()}
    held = dict(
        val=cached(bank, cache, job.repos, count("val", 128), view, "val", True, noise),
        seen=cached(bank, cache, job.repos, count("held", PANEL), view, "held", True, noise),
        new=cached(bank, cache, NEW, PANEL, view, "held", True, noise),
        family=cached(bank, cache, job.family, PANEL, view, "held", True, noise),
    )
    return train, held


def run(job, root):
    """Train one reader and score it. Returns the summary and writes per-unit records."""
    import torch

    from .weight_lm import FitConfig, LMConfig, WeightLM, evaluate, fit, scored

    root = Path(root)
    out = root / "runs" / f"{job.name}.json"
    if out.exists():
        return read(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    bank = Bank(root / "zoo", tuple(dict.fromkeys(job.repos + NEW + job.family)))
    train, held = panels(bank, root / "cache", job)
    codec = job.codec
    tokens = render(train, codec, seed=job.seed)
    rendered = {name: render(data, codec, seed=job.seed) for name, data in held.items()}
    width, depth, heads = SIZES[job.size]
    torch.manual_seed(seedof("weight-lm-init", job.seed) % 2**31)
    model = WeightLM(
        LMConfig(tokens["vocab"], tokens["tokens"].shape[1], width, depth, heads, codec.vocab)
    )
    cfg = FitConfig(
        steps=job.steps,
        batch=job.batch,
        lr=job.lr or RATES[job.size],
        seed=job.seed,
        eval_every=250,
        patience=PATIENCE,
    )

    def probe():
        scores = evaluate(model, rendered["val"], codec)
        return dict(write=scores["bits"]["write"], read=scores["bits"]["read"], r2=scores["r2"])

    trace = root / "runs" / f"{job.name}.jsonl"  # one line per evaluation, readable mid-run
    trace.write_text("")

    def log(row):
        with open(trace, "a") as f:
            f.write(json.dumps(row) + "\n")

    start = time.monotonic()
    counted = scored(tokens["kinds"], WRITE if job.score == "write" else None)
    history = fit(model, tokens["tokens"], rendered["val"]["tokens"], cfg, log, probe, counted)
    seconds = time.monotonic() - start
    best = min(history, key=lambda r: r["val"])
    result = dict(
        job=asdict(job),
        params=model.size(),
        sequences=len(tokens["tokens"]),
        positions=int(tokens["tokens"].shape[1]),
        steps=history[-1]["step"],
        best_step=best["step"],
        seconds=seconds,
        history=history,
        tiers={},
    )
    arrays = {}
    for name in TIERS + ("val",):
        scores = evaluate(model, rendered[name], codec)
        result["tiers"][name] = dict(bits=scores["bits"], r2=scores["r2"], cosine=scores["cosine"])
        arrays[f"{name}_write"] = scores["unit_bits"]["write"]
        arrays[f"{name}_read"] = scores["unit_bits"]["read"]
        arrays[f"{name}_coord_write"] = scores["coord_bits"]["write"]
        arrays[f"{name}_coord_read"] = scores["coord_bits"]["read"]
        arrays[f"{name}_position"] = scores["position_bits"]
        arrays[f"{name}_err"], arrays[f"{name}_power"] = scores["unit_err"], scores["unit_power"]
        arrays[f"{name}_group"], arrays[f"{name}_repo"] = (
            rendered[name]["group"],
            rendered[name]["repo"],
        )
    np.savez(root / "runs" / f"{job.name}.npz", **arrays)
    torch.save(model.state_dict(), root / "runs" / f"{job.name}.pt")
    write(out, result)
    return result


def _work(args):
    job, root = args
    try:
        result = run(job, root)
        tier = result["tiers"]["new"]
        return (
            job.name,
            f"write {tier['bits']['write']:.4f} r2 {tier['r2']:+.4f} {result['seconds']:.0f}s",
        )
    except Exception as exc:  # report and keep the sweep alive
        return job.name, f"FAILED {type(exc).__name__}: {exc}"


def sweep(jobs, root, workers=4):
    """Run pending jobs in parallel, one thread each. Finished jobs are skipped."""
    root = Path(root)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not (root / "runs" / f"{j.name}.json").exists()]
    bank = Bank(
        root / "zoo", tuple(dict.fromkeys(r for j in pending for r in j.repos + NEW + j.family))
    )
    for job in pending:  # fill the cache once, before any worker needs it
        panels(bank, root / "cache", job)
    print(f"{len(pending)} of {len(jobs)} jobs pending", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(_work, (job, str(root))) for job in pending]
        for future in as_completed(futures):
            name, message = future.result()
            print(time.strftime("%H:%M:%S"), name, message, flush=True)


def twin(job, control="pair", small=False):
    """The same run on scrambled data. `small` suits scrambles that leave only marginals."""
    job = replace(job, name=f"{job.name}+{control}", codec=replace(job.codec, control=control))
    return replace(job, size="xs", steps=6000) if small else job


def plan(arms):
    """The dry-run design. Each arm changes one thing about the base cell.

    A twin mirrors its run wherever the scramble leaves structure to learn. A `pair` twin
    in a raw view and every `coord` and `mix` twin can learn only marginals, so those are
    small. A `noise` twin is full size: vocabulary axes overlap, and how they overlap is
    learnable.
    """
    base = Job("base")
    cell = lambda name, **changes: replace(base, name=name, **changes)
    blocked = cell("blocked", codec=Codec(layout="blocked"))
    spectral = cell("spectral", view=View(basis="spectral"))
    token = cell("token", view=View(basis="token"), family=KIN)
    common = cell("common", view=View(basis="common"), family=KIN)
    wide = lambda c: cell(f"coords-{c}", view=View(coords=c), batch=64 * 32 // c)
    several = cell("context-4", codec=Codec(layout="interleaved", units=4), batch=16)
    matched = lambda job: [job, twin(job, "noise")]  # what the view adds changes with size and data
    jobs = {
        "base": [base, twin(base), twin(base, "coord", small=True)],
        # Capacity at fixed data, data at fixed capacity, and how gently the reader is trained.
        "size": [cell(f"size-{s}", size=s) for s in ("xxs", "xs", "m", "l")],
        "data": [cell(f"data-{g}", groups=g, pool=base.groups) for g in (500, 2000, 8000)],
        "rate": [cell(f"rate-{lr}", lr=lr) for lr in (2.5e-4, 1e-3, 2e-3)],
        "seeds": [cell(f"seed-{s}", seed=s) for s in (1, 2, 3, 4)],
        # The same seeds with loss on write coordinates only. Reads are noise in a raw view.
        "focus": [cell(f"focus-{s}", seed=s, score="write") for s in (3, 4)],
        # How the same numbers are laid out.
        "layout": [blocked, twin(blocked, small=True)],
        "basis": [spectral, twin(spectral)]
        + [twin(spectral, "coord", small=True), twin(spectral, "mix", small=True)],
        # Coordinates named by vocabulary entries, which mean the same in every checkpoint.
        # `token` draws 32 names from 1,024 for each group. `common` always shows the same 32.
        "token": [token, twin(token)],
        "common": [common, twin(common), twin(common, "noise")]
        + [twin(common, "coord", small=True), twin(common, "mix", small=True)]
        + [
            j
            for s in ("xxs", "xs", "m")
            for j in matched(replace(common, name=f"common-{s}", size=s))
        ]
        + [
            j
            for g in (500, 2000, 8000)
            for j in matched(replace(common, name=f"common-data-{g}", groups=g, pool=base.groups))
        ],
        # Same tokens per step throughout, so each of these arms costs what the base cell costs.
        "coords": [j for c in (8, 16, 64, 128) for j in (wide(c), twin(wide(c), small=True))],
        "context": [several, twin(several, small=True)],
        # How many independently trained checkpoints the reader learns from, at equal tokens.
        "checkpoints": [
            cell(f"checkpoints-{order}-{n}", repos=_ordered(order)[:n], groups=2000)
            for order, counts in ((0, (1, 2, 5, 10, 20)), (1, (1, 2, 5)))
            for n in counts
        ],
        # Other recipes change the scale and bias tokens a twin must model, so each needs its own.
        "families": [
            j
            for n in (1, 2, 4, 8, 16)
            for wider in [cell(f"families-{n}", repos=SEEN + EXTRA[:n])]
            for j in (wider, twin(wider, small=True))
        ],
    }
    unknown = set(arms) - set(jobs)
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    return [job for arm in arms for job in jobs[arm]]


def _ordered(order):
    """Training checkpoints in a fixed shuffled order. The first must hold enough units."""
    rng = np.random.default_rng(seedof("checkpoint-order-v1", order))
    large = [r for r in SEEN if "H-768" in r and int(r.split("L-")[1].split("_")[0]) >= 6]
    first = large[int(rng.integers(len(large)))]
    rest = [r for r in SEEN if r != first]
    return (first, *(rest[i] for i in rng.permutation(len(rest))))


# Reading results.


def load(root):
    root = Path(root) / "runs"
    out = {}
    for path in sorted(root.glob("*.json")):
        result = read(path)
        with np.load(path.with_suffix(".npz")) as f:
            result["arrays"] = {k: f[k] for k in f.files}
        out[result["job"]["name"]] = result
    return out


def gain(real, control, tier, role="write", rng=None, draws=2000):
    """Bits per coordinate saved against the control, paired by group.

    Every control shows the same units in each group. Against `pair` the saving on write
    coordinates is what reading a unit's own input told the reader. Against `mix` it is
    what the rest of the unit told it. Against `coord` it is everything that depends on
    which coordinate a value sits at. Against `noise` it is what the unit's direction adds
    to what the view's axes impose on any vector.
    Sequences resample in whole groups. The interval reflects the evaluation panel only.
    It does not include variation between training runs.
    """
    g, m = real["job"]["view"]["group"], real["job"]["view"]["coords"]
    a = real["arrays"][f"{tier}_{role}"].reshape(-1, g)
    b = control["arrays"][f"{tier}_{role}"].reshape(-1, g)
    per_group = (b - a).mean(1) / m
    rng = rng or np.random.default_rng(0)
    boot = per_group[rng.integers(len(per_group), size=(draws, len(per_group)))].mean(1)
    return float(per_group.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def explained(result, tier):
    """Share of write-vector energy the expected prediction accounts for, with an interval."""
    a = result["arrays"]
    g = result["job"]["view"]["group"]
    err, power = a[f"{tier}_err"].reshape(-1, g).sum(1), a[f"{tier}_power"].reshape(-1, g).sum(1)
    rng = np.random.default_rng(0)
    index = rng.integers(len(err), size=(2000, len(err)))
    boot = 1 - err[index].sum(1) / power[index].sum(1)
    return (
        float(1 - err.sum() / power.sum()),
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    )


def reference(runs, result, control="pair"):
    """The control run scored on the same panels, matched in size and data where it must be.

    Panels for unseen checkpoints depend only on the view and codec. A control that leaves
    only marginals sits at the same level at every size, so any such run pairs with any
    real run. A control that still learns does not. A `noise` twin learns what the view's
    axes impose, and outside the raw view a `pair` twin learns that too. Those pair only
    with a real run of the same size trained on the same units.
    """
    job = result["job"]
    plain = lambda codec: {k: v for k, v in codec.items() if k != "control"}
    family = lambda j: list(j.get("family", FAMILIES))
    matches = [
        r
        for r in runs.values()
        if r["job"]["codec"]["control"] == control
        and r["job"]["view"] == job["view"]
        and plain(r["job"]["codec"]) == plain(job["codec"])
        and family(r["job"]) == family(job)
    ]
    keys = ("repos", "size", "groups", "seed")
    if control == "noise" or (control == "pair" and job["view"].get("basis", "raw") != "raw"):
        matches = [r for r in matches if all(r["job"][k] == job[k] for k in keys[:3])]
    return max(matches, key=lambda r: [r["job"][k] == job[k] for k in keys], default=None)


def yardstick(train, panel, codec, grid=41, rounds=200):
    """Bits per write coordinate an ideal reader of one linear coupling would save.

    The ideal reader models each unit's (read, write) pairs as draws from a bivariate
    normal with a single correlation, quantized like the tokens. It knows how that
    correlation is distributed among training units with the same width and depth tokens.
    `prior` predicts from that alone. `context` also updates on the unit's own earlier
    pairs. These locate the trained readers. They are not bounds: a reader can use the
    scale and bias tokens, or structure that one correlation does not capture.
    """
    half, step = (codec.levels - 1) // 2, codec.step
    edges = np.concatenate(([-8.0], (np.arange(codec.levels - 1) - half + 0.5) * step, [8.0]))
    c = np.linspace(-0.95, 0.95, grid)[:, None, None, None]
    lo, hi = edges[:-1, None], edges[1:, None]
    x = lo + (hi - lo) * (np.arange(64) + 0.5) / 64  # read values inside each level
    weight = np.exp(-0.5 * x**2)
    inside = ndtr((edges[None, None, None, :] - c * x[None, :, :, None]) / np.sqrt(1 - c**2))
    table = ((inside[..., 1:] - inside[..., :-1]) * weight[None, :, :, None]).sum(2) / weight.sum(
        1
    )[None, :, None]
    logp = np.log(np.maximum(table, 1e-12))  # [correlation, read level, write level]

    def pairs(data):
        a, b = quantize(data["zin"], codec), quantize(data["zout"], codec)
        cell = np.searchsorted(WIDTHS, data["width"]) * 8 + np.minimum(
            (data["depth"] * 8).astype(int), 7
        )
        m = a.shape[-1]
        return logp[:, a.reshape(-1, m), b.reshape(-1, m)], np.repeat(cell, a.shape[1])

    def fit(like):
        """Maximum-likelihood mixing weights over the grid, by expectation maximization."""
        prior = np.full(grid, 1 / grid)
        like = np.exp(like - like.max(0))
        for _ in range(rounds):
            post = prior[:, None] * like
            prior = (post / post.sum(0)).mean(1)
        return prior

    seen, cells = pairs(train)
    priors = {k: fit(seen[:, cells == k].sum(-1)) for k in np.unique(cells)}
    everywhere = fit(seen.sum(-1))
    like, cells = pairs(panel)
    start = np.log(np.stack([priors.get(k, everywhere) for k in cells], 1) + 1e-300)
    null = like[grid // 2]  # zero correlation: the write level given nothing
    fixed = np.log2(np.exp(start[:, :, None] + like).sum(0)) - null / np.log(2)
    before = start[:, :, None] + np.cumsum(like, -1) - like  # evidence from earlier pairs only
    before -= before.max(0)
    post = np.exp(before) / np.exp(before).sum(0)
    updated = np.log2((post * np.exp(like)).sum(0)) - null / np.log(2)
    return dict(
        prior=float(fixed.mean()), context=float(updated.mean()), by_coordinate=updated.mean(0)
    )


def by_coordinate(real, control, tier, role="write"):
    """Gain at each coordinate of a vector, in the order the reader met them."""
    a = real["arrays"][f"{tier}_coord_{role}"].astype(np.float64)
    b = control["arrays"][f"{tier}_coord_{role}"].astype(np.float64)
    return (b - a).mean(tuple(range(a.ndim - 1)))


def summary(runs):
    """One row per real run: held-out bits, explained share and paired gains by tier.

    `gain` is against the pair control. `read_total` and `write_total` are against the
    coord control, `read_context` and `write_context` against the mix control, and
    `read_direction` and `write_direction` against the noise control, where those were run
    for the same view.
    """
    rows = []
    for name, result in runs.items():
        job = result["job"]
        if job["codec"]["control"] != "real":
            continue
        control, scramble, mixed, fog = (reference(runs, result, c) for c in CONTROLS[1:])
        row = dict(
            name=name,
            size=job["size"],
            params=result["params"],
            sequences=result["sequences"],
            positions=result["positions"],
            checkpoints=len(job["repos"]),
            steps=result["steps"],
            best_step=result["best_step"],
            tokens=result["steps"] * job["batch"] * result["positions"],
            seconds=result["seconds"],
            control=control and control["job"]["name"],
        )
        for tier in TIERS:
            row[f"{tier}_bits"] = result["tiers"][tier]["bits"]["write"]
            row[f"{tier}_read_bits"] = result["tiers"][tier]["bits"]["read"]
            row[f"{tier}_r2"] = explained(result, tier)
            for key, other, role in (
                ("gain", control, "write"),
                ("read_total", scramble, "read"),
                ("write_total", scramble, "write"),
                ("read_context", mixed, "read"),
                ("write_context", mixed, "write"),
                ("read_direction", fog, "read"),
                ("write_direction", fog, "write"),
            ):
                same_panel = other and (tier != "seen" or other["job"]["repos"] == job["repos"])
                row[f"{tier}_{key}"] = gain(result, other, tier, role) if same_panel else None
        rows.append(row)
    return rows


def slope(x, y):
    """Least-squares exponent of y against x on log axes, with its standard error."""
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    design = np.stack((x, np.ones_like(x)), 1)
    coef, residual, *_ = np.linalg.lstsq(design, y, rcond=None)
    dof = max(len(x) - 2, 1)
    sigma2 = float(residual[0]) / dof if len(residual) else 0.0
    se = float(np.sqrt(sigma2 / ((x - x.mean()) ** 2).sum()))
    return float(coef[0]), se, float(np.exp(coef[1]))


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the weight-model dry run sweeps")
    p.add_argument("--root", required=True, help="directory holding zoo/, cache/ and runs/")
    p.add_argument("--arms", nargs="+", default=["base", "size", "data"], help="see plan()")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--list", action="store_true", help="print the jobs and exit")
    p.add_argument("--report", action="store_true", help="print one row per finished run")
    args = p.parse_args(argv)
    if args.report:
        print(json.dumps(summary(load(args.root)), allow_nan=False, indent=1))
        return
    jobs = plan(args.arms)
    if args.list:
        for job in jobs:
            print(json.dumps(asdict(job)))
        return
    sweep(jobs, args.root, args.workers)


if __name__ == "__main__":
    main()
