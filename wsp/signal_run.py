"""Separate two-output forecast diagnostic. No change to the original launch rules."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import uuid

import numpy as np

from .common import digest, read, write, lock, seedof
from .panels import QWEN_SHA
from .weight_signal import inputs, targets, validate, compare, SIZES

FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MILESTONES = (1024, 2048, 4096, 8192)


def seal(root, seed):
    """Freeze both diagnostic endpoints before collecting or opening reserved outcomes."""
    paths = {}
    for arm in ("fresh", "repeat"):
        out = root / f"{arm}-{seed}"
        if not (out / "latest.json").is_file():
            raise ValueError("finish both arms before confirmation")
        last = read(out / "latest.json")
        n = MILESTONES[-1]
        if last["seen"] != n or last["checkpoint"] != read(out / f"block-{n}.json")["checkpoint"]:
            raise ValueError("finish both arms before confirmation")
        paths[arm] = last["checkpoint"]
    if paths["fresh"] == paths["repeat"]:
        raise ValueError("endpoints must be distinct after the fork")
    lock(root / "confirmation.json", dict(paths=paths, seed=seed, n=n))


def collect(remote, root, split, count, *, seed=0):
    """Publish only validated eight-panel shards and resume by shard."""
    if not 0 < count <= SIZES[split] or count % 8:
        raise ValueError("count must be a multiple of eight within the split")
    if split == "confirm":
        seal(root, seed)
    machine = remote.call("rendering", chat=True)
    if machine["subject"] != QWEN_SHA or machine["rendering"] != "chat":
        raise ValueError("wrong subject or rendering")
    lock(root / "settings.json", machine)
    nonce = root / "collection-id.json"
    if not nonce.exists():
        lock(nonce, {"id": uuid.uuid4().hex})
    run_id = read(nonce)["id"]
    for start in range(0, count, 8):
        dst = root / split / f"{start:04}.json"
        settings = dict(machine=machine, split=split, start=start)
        if dst.exists():
            rows = read(dst)["panels"]
            if read(dst)["hash"] != digest([settings, rows]):
                raise ValueError("local shard changed")
        else:
            out = "/content/bank-signal-" + digest([settings, "v1", run_id])[:24]
            t = monotonic()
            signature = remote.call("weight_signal", split=split, start=start, out=out)
            with TemporaryDirectory() as folder:
                remote.download(out, folder)
                rows = read(Path(folder) / "panels.json")
                if read(Path(folder) / "settings.json") != settings or digest(rows) != signature:
                    raise ValueError("remote shard changed")
            for i, row in zip(range(start, start + 8), rows, strict=True):
                validate(row, split, i)
            write(
                dst,
                dict(panels=rows, hash=digest([settings, rows]), seconds=monotonic() - t),
                immutable=True,
            )
        print(f"{split} {start + 8} panels", flush=True)


def load(root, split, count):
    machine = read(root / "settings.json")
    if machine["subject"] != QWEN_SHA or machine["rendering"] != "chat":
        raise ValueError("wrong subject or rendering")
    if count % 8 or not 0 < count <= SIZES[split]:
        raise ValueError("invalid count")
    result = []
    for start in range(0, count, 8):
        chunk = read(root / split / f"{start:04}.json")
        settings = dict(machine=machine, split=split, start=start)
        if chunk["hash"] != digest([settings, chunk["panels"]]):
            raise ValueError("corrupt shard")
        for i, row in zip(range(start, start + 8), chunk["panels"], strict=True):
            validate(row, split, i)
            result.append(row)
    return result


def schedule(arm, n, seed):
    """Exactly one optimizer update per four candidate rows. Identical first block."""
    if arm not in ("fresh", "repeat") or n not in MILESTONES:
        raise ValueError("unsupported run")
    for block in range(n // 1024):
        rng = np.random.default_rng(seedof("order", seed, block))
        offset = block * 1024 if arm == "fresh" else 0
        for batch in rng.permutation(1024).reshape(-1, 4):
            yield [divmod(int(i) + offset, 8) for i in batch]


def _batch(backend, rows):
    # Reuse the tested multi-target layout. Only the first two *auxiliary*
    # locations are read. The existing direct score and intact loss are unused.
    from .forecast import forecast_batch

    data, positions, ledger = forecast_batch(
        backend.fmt.tokenizer, rows, {"slots": 1}, context=backend.cfg.context
    )
    return data, positions, ledger["positions"]


def _values(logps, positions):
    from .forecast import _readout

    return _readout(logps, positions)[:, 1:3]


def step(backend, client, data_rows, y):
    import torch

    begin = monotonic()
    data, positions, n = _batch(backend, data_rows)

    def loss(_, logps):
        z = _values(logps, positions)
        error = z - torch.as_tensor(y, dtype=z.dtype, device=z.device)
        mse = error.float().square().mean()
        if not torch.isfinite(mse):
            raise FloatingPointError("nonfinite signal loss")
        return mse, {"signal_mse": float(mse.detach())}

    result = client.forward_backward_custom(data, loss).result()
    mse = float(result.metrics["signal_mse"])
    if not np.isfinite(mse):
        raise FloatingPointError("invalid signal metric")
    client.optim_step(backend.optimizer).result()
    backend.charge("signal", forward=n, train=n, seconds=monotonic() - begin)
    return mse


def measure(backend, client, groups, scale, *, cache=None):
    preds = {}
    for treatment in ("correct", "swapped", "masked"):
        values = []
        for j, group in enumerate(groups):
            rows = inputs(group, backend.fmt.tokenizer, treatment)
            for i in (0, 4):
                t = monotonic()
                data, pos, n = _batch(backend, rows[i : i + 4])
                # A single endpoint can require thousands of hosted forwards.
                # Keep each frozen four-row result independently resumable.
                path = cache / treatment / f"{j:04d}-{i}.json" if cache is not None else None
                key = digest([rows[i : i + 4], pos, list(scale)])
                if path is not None and path.exists():
                    item = read(path)
                    batch = item["predictions"]
                    if item["inputs"] != key or digest(batch) != item["hash"]:
                        raise ValueError("changed signal readout batch")
                else:
                    raw = client.forward(data, "cross_entropy").result()
                    logps = [o["logprobs"].to_torch() for o in raw.loss_fn_outputs]
                    batch = (_values(logps, pos).detach().cpu().numpy() * scale).tolist()
                    backend.charge("check_" + treatment, forward=n, seconds=monotonic() - t)
                    if path is not None:
                        lock(path, dict(inputs=key, predictions=batch, hash=digest(batch)))
                if np.asarray(batch).shape != (4, 2) or not np.isfinite(batch).all():
                    raise ValueError("invalid signal batch")
                values.extend(batch)
        preds[treatment] = np.asarray(values).reshape(len(groups), 8, 2)
    return dict(
        ids=[g["request"] for g in groups],
        panel_hash=digest(groups),
        loss=compare(groups, preds),
        predictions={k: v.tolist() for k, v in preds.items()},
    )


def run(root, arm, n, seed, probe, confirm=False, *, eval_rows=4):
    from dataclasses import asdict
    from .tinker_backend import Backend, Config

    if arm not in ("fresh", "repeat") or n not in MILESTONES:
        raise ValueError("unsupported run")
    if type(eval_rows) is not int or eval_rows < 4 or eval_rows % 4:
        raise ValueError("choose a positive multiple of four for evaluation")
    cfg = Config(model=FREE, allow_paid=False, ttl=86400)
    if not (
        cfg.model == FREE
        and not cfg.allow_paid
        and probe.get("passed")
        and digest(probe["config"]) == digest(asdict(cfg))
    ):
        raise ValueError("requires the free Mini continuous-loss check")
    out = root / f"{arm}-{seed}"
    train = load(root, "train", n // 8 if arm == "fresh" else 128)
    dev = load(root, "dev", SIZES["dev"])
    # Fixed normalization from the common 1,024 rows, no access to future labels.
    y = np.asarray([targets(g) for g in train])
    scale = np.sqrt((y[:128] ** 2).mean((0, 1)))
    if not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("unusable labels in initial shard")
    lock(
        out / "config.json",
        dict(
            study="exploratory_signal",
            arm=arm,
            seed=seed,
            cfg=asdict(cfg),
            scale=scale.tolist(),
            dev=digest(dev),
            version="v1",
        ),
    )
    for i in range(0, len(train), 128):
        lock(out / f"train-{i}.json", digest(train[i : i + 128]))
    state = out / "latest.json"
    prev = read(state) if state.exists() else {"seen": 0}
    if prev["seen"] > n or (confirm and prev["seen"] != n):
        raise ValueError("confirm only an existing frozen endpoint")
    final_lock = root / "confirmation.json"
    if not confirm and final_lock.exists():
        raise ValueError("this diagnostic is frozen for confirmation")
    if confirm:
        if n != MILESTONES[-1]:
            raise ValueError("confirm only the final predeclared endpoint")
        seal(root, seed)
        if (out / f"confirm-{n}.json").exists():
            raise FileExistsError("confirmation result already present")
    if arm == "repeat" and not prev["seen"]:
        # Resume the very same trained state, including optimizer, at the fork.
        shared = root / f"fresh-{seed}"
        if read(shared / "train-0.json") != digest(train):
            raise ValueError("first block mismatch")
        first = read(shared / "block-1024.json")
        prev = dict(seen=1024, checkpoint=first["checkpoint"])
        write(state, prev)
    backend = Backend(cfg, out=out)
    tokenizer = backend.fmt.tokenizer
    client = backend.new(seed, prev.get("checkpoint"), resume=bool(prev["seen"]))

    def evaluate(groups, seen, split):
        cache = out / "predictions" / f"{split}-{seen}"
        lock(
            cache / "design.json",
            dict(
                checkpoint=read(state)["checkpoint"] if seen else None,
                panels=digest(groups),
                scale=scale.tolist(),
                arm=arm,
                seed=seed,
            ),
        )
        if eval_rows == 4:
            result = measure(backend, client, groups, scale, cache=cache)
        else:
            from .signal_batch import measure as batched_measure

            result = batched_measure(
                backend, client, groups, scale, cache=cache, rows_per_call=eval_rows
            )
        return dict(
            **result,
            arm=arm,
            seed=seed,
            split=split,
            seen=seen,
            checkpoint=read(state)["checkpoint"] if seen else None,
            prediction_hash=digest(result["predictions"]),
        )

    if confirm:
        groups = load(root, "confirm", SIZES["confirm"])
        result = out / f"confirm-{n}.json"
        if result.exists():
            raise FileExistsError(result)
        write(result, evaluate(groups, n, "confirm"), immutable=True)
        return

    def assess(seen):
        p = out / f"dev-{seen}.json"
        if not p.exists():
            write(p, evaluate(dev, seen, "dev"), immutable=True)

    if prev["seen"] in (0, *MILESTONES):
        if arm == "repeat" and prev["seen"] == 1024:
            lock(out / "dev-1024.json", read(root / f"fresh-{seed}" / "dev-1024.json"))
        else:
            assess(prev["seen"])
    from functools import lru_cache

    @lru_cache(maxsize=128)
    def encoded(g):
        return inputs(train[g], tokenizer)

    losses = []
    for k, batch in enumerate(schedule(arm, n, seed), 1):
        seen = k * 4
        if seen <= prev["seen"]:
            continue
        x = [encoded(g)[i] for g, i in batch]
        labels = np.stack([y[g, i] for g, i in batch]) / scale
        losses.append(step(backend, client, x, labels))
        if seen % 512 == 0:
            uri = client.save_state(f"signal-{seen}", ttl_seconds=cfg.ttl).result().path
            write(out / f"block-{seen}.json", dict(losses=losses, checkpoint=uri))
            write(state, dict(seen=seen, checkpoint=uri))
            losses = []
            print(f"{arm} {seen} presentations", flush=True)
        if seen in MILESTONES:
            assess(seen)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("collect", "fit", "confirm"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--session")
    p.add_argument("--split", choices=list(SIZES), default="train")
    p.add_argument("--panels", type=int, default=8)
    p.add_argument("--arm", choices=["fresh", "repeat"], default="fresh")
    p.add_argument("--seen", type=int, choices=MILESTONES, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probe", type=Path)
    p.add_argument(
        "--eval-rows", type=int, default=4, help="held-out forward batch size, multiple of four"
    )
    p.add_argument("--verified-free-storage", action="store_true")
    a = p.parse_args()
    if a.command == "collect":
        from .colab import Colab

        if not a.session:
            p.error("need deployed session")
        collect(Colab(a.session), a.root, a.split, a.panels, seed=a.seed)
    else:
        if not a.verified_free_storage or not a.probe:
            p.error("verify free storage status and provide a calibration report")
        run(
            a.root,
            a.arm,
            a.seen,
            a.seed,
            read(a.probe),
            a.command == "confirm",
            eval_rows=a.eval_rows,
        )


if __name__ == "__main__":
    main()
