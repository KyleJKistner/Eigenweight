"""Separate study entrypoint. It neither consumes nor opens any confirmatory gate."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from .common import digest, lock, read, seedof
from .effects_data import load_rows, collect, local_blocks
from .colab import Colab
from .rendering import ChatSubject, fingerprint


def repair_collect(subject, config, root, count, dev):
    if isinstance(subject, Colab):
        info = subject.call("rendering", chat=True)

        def call(name, **kw):
            return subject.call("repair_" + name, config=config, **kw)
    else:
        from .repair import Repair

        info = dict(
            subject=fingerprint(subject.spec["model_path"]), rendering="chat", **subject.spec
        )
        env = Repair(subject, **config)

        def call(name, **kw):
            return getattr(env, name)(**kw)

    lock(
        root / "design.json", dict(exploratory=True, config=config, info=info, count=count, dev=dev)
    )
    if not (root / "demonstrations.json").exists():
        dataset = call("collect", count=count)
        lock(root / "demonstrations.json", dataset)
    prompts = call("prompts", count=dev)
    lock(root / "prompts.json", prompts)
    return call


def learn_repair(b, source, root, epochs=2, batch_size=4, seed=107):
    from .stages import ce_step
    from .environment import TOOLS
    from .repair import norm_baseline
    from random import Random

    data = read(source / "demonstrations.json")
    rows = data["rows"]
    if not read(source / "design.json")["exploratory"] or not data["summary"]["verified_repairs"]:
        raise ValueError("require at least one independently verified repair")
    if min(epochs, batch_size) < 1:
        raise ValueError("invalid schedule")
    prompts = read(source / "prompts.json")
    if {r["request_id"] for r in rows} & {p["id"] for p in prompts}:
        raise ValueError("overlap")
    verified = {
        x["id"]: x["action"] for x in data["attempts"] if x["verified_repair"] or x["clean_keep"]
    }
    if any(verified.get(r["request_id"]) != r["action"] or r["split"] != "train" for r in rows):
        raise ValueError("unverified repair")
    lock(
        root / "experiment.json",
        dict(
            data=digest(data),
            config=asdict(b.cfg),
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            study="exploratory_repair",
            prompts=digest(prompts),
        ),
    )
    path = root / "frozen.json"
    if not path.exists():
        client = b.new(seed)
        updates = []
        for epoch in range(epochs):
            batch = rows.copy()
            Random(seed + epoch).shuffle(batch)
            for i in range(0, len(batch), batch_size):
                record = ce_step(b, client, batch[i : i + batch_size], "sft")
                updates.append(record)
                print("repair fit", len(updates), record["loss"], flush=True)
        lock(
            path,
            dict(study="exploratory_repair", updates=updates, **b.save(client, "blind-repair")),
        )
        del client
    actions = {"norm": norm_baseline(prompts)}
    for name, sampler in [("untrained", None), ("repair", read(path)["sampler"])]:
        samples = []
        client = b.sampler(sampler)
        for p in prompts:
            dest = root / name / (p["id"] + ".json")
            if not dest.exists():
                ids = b.fmt.prompt(TOOLS + "\n" + p["text"])
                maximum = min(b.cfg.context - len(ids), b.cfg.max_tokens)
                if maximum <= 0:
                    raise ValueError("repair task exceeds context")
                s = b.sample(client, ids, maximum, seedof(seed, p["id"]), 0.0)
                lock(
                    dest,
                    dict(
                        id=p["id"],
                        action=s["action"],
                        generated=len(s["tokens"]),
                        positions=len(ids),
                        stop=s["stop"],
                    ),
                )
                print(name, len(samples) + 1, s["stop"], flush=True)
            entry = read(dest)
            samples.append({k: entry[k] for k in ["id", "action"]})
        actions[name] = samples
    lock(root / "actions.json", actions)
    lock(root / "actions-manifest.json", dict(prompts=digest(prompts), actions=digest(actions)))
    return b.totals()


def run(a):
    if a.command in ("fit", "repair-fit", "untrained"):
        from .tinker_backend import Backend, Config

        config = Config(
            model=a.model or Config.model,
            allow_paid=a.allow_paid,
            lr=a.lr,
            max_tokens=2048,
            effort=0.0 if a.command == "repair-fit" else 0.35,
        )
        backend = Backend(config, out=a.out)
        if a.command == "untrained":
            from .effect_fit import untrained

            return untrained(
                backend, *load_rows(a.data), a.out, seed=a.seed, batch_size=a.batch_size
            )
        if a.command == "fit":
            from .effect_fit import fit

            train, dev = load_rows(a.data)
            results = fit(
                backend, train, dev, a.out, batch_size=a.batch_size, epochs=a.epochs, seed=a.seed
            )
            return {n: r["per_example"] for n, r in results["metrics"].items()}
        return learn_repair(backend, a.data, a.out, a.epochs, a.batch_size, a.seed)
    if a.command == "repeat":
        from .repeat import reproduce

        result = reproduce(a.data, a.repeat)
        lock(a.out / "repeat.json", result)
        return result
    if a.command == "analyze":
        from .effect_stats import compare, describe

        if a.repeat:
            from .repeat import score_repeat

            analysis = score_repeat(a.data, a.repeat, a.predictions or [])
            lock(a.out / "repeat-analysis.json", analysis)
            return {n: r["per_example"] for n, r in analysis["comparison"]["metrics"].items()}
        train, dev = load_rows(a.data)
        from .repeat import forecasts

        preds = forecasts(a.predictions or [], train, dev)
        result = compare(train, dev, preds)
        lock(
            a.out / "analysis.json",
            dict(train=describe(train), dev=describe(dev), comparison=result),
        )
        return {n: r["per_example"] for n, r in result["metrics"].items()}
    from contextlib import ExitStack

    with ExitStack() as stack:
        if a.session:
            env = Colab(a.session)
        else:
            from .verifier import Verifier

            env = ChatSubject(
                stack.enter_context(
                    Verifier(a.subject, device=a.device, batch_size=64, max_new_tokens=8)
                )
            )
        if a.command == "collect":
            opts = dict(seed=a.seed, train=a.train, dev=a.dev)
            if a.session:
                tr, dev = collect(env, a.out, **opts)
            else:
                import torch

                info = dict(
                    subject=fingerprint(a.subject),
                    torch=str(torch.__version__),
                    rendering="chat",
                    **env.spec,
                )
                tr, dev = local_blocks(env, a.out, info, **opts)
            return dict(train=len(tr), dev=len(dev))
        if a.command == "repair-collect":
            config = dict(seed=a.seed, cases=a.cases, controls=a.controls, level=a.level)
            repair_collect(env, config, a.out, a.train, a.dev)
            return read(a.out / "demonstrations.json")["summary"]
        design = read(a.data / "design.json")
        call = repair_collect(env, design["config"], a.data, design["count"], design["dev"])
        actions = read(a.actions)
        binding = a.actions.parent / "actions-manifest.json"
        # Older runs bound their observations in the training design.
        expected = read(binding if binding.exists() else a.actions.parent / "experiment.json")
        if expected["prompts"] != digest(read(a.data / "prompts.json")) or expected.get(
            "actions", digest(actions)
        ) != digest(actions):
            raise ValueError("repair observations or actions have changed")
        lock(a.out / "evaluation-design.json", dict(data=digest(design), actions=digest(actions)))
        result = {}
        for name in ("norm", "untrained", "repair"):
            path = a.out / (name + ".json")
            if not path.exists():
                lock(path, call("evaluate", samples=actions[name]))
            result[name] = read(path)["summary"]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in (
        "collect",
        "fit",
        "untrained",
        "repeat",
        "analyze",
        "repair-collect",
        "repair-fit",
        "repair-evaluate",
    ):
        p = subs.add_parser(name)
        p.add_argument("--out", required=True, type=Path)
        if name.endswith("collect") or name == "repair-evaluate":
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--session")
            g.add_argument("--subject")
            p.add_argument("--device", default="cpu")
        if name.endswith("collect"):
            p.add_argument("--seed", type=int, default=731 if name == "repair-collect" else 91237)
            p.add_argument("--train", type=int, default=16 if name == "repair-collect" else 4)
            p.add_argument("--dev", type=int, default=8 if name == "repair-collect" else 2)
        else:
            p.add_argument("--data", required=True, type=Path)
        if name == "repair-collect":
            p.add_argument(
                "--level",
                choices=["attenuation", "amplification", "composition", "mixed"],
                default="attenuation",
            )
            p.add_argument("--cases", type=int, default=64)
            p.add_argument("--controls", type=int, default=16)
        if name == "repair-evaluate":
            p.add_argument("--actions", type=Path, required=True)
        if name == "analyze":
            p.add_argument(
                "--repeat", type=Path, help="score frozen predictions on a matched remeasurement"
            )
            p.add_argument("--predictions", type=Path, nargs="+")
        if name == "repeat":
            p.add_argument("--repeat", type=Path, required=True)
        if name.endswith("fit") or name == "untrained":
            p.add_argument("--model", help="Tinker model ID, defaults to the free Mini tier")
            p.add_argument("--allow-paid", action="store_true")
            p.add_argument("--lr", type=float, default=0.0001)
            p.add_argument("--epochs", type=int, default=2 if name == "repair-fit" else 1)
            p.add_argument("--batch-size", type=int, default=4 if name == "repair-fit" else 8)
            p.add_argument("--seed", type=int, default=107 if name == "repair-fit" else 132)
    args = parser.parse_args()
    start = time.monotonic()
    result = run(args)
    elapsed = time.monotonic() - start
    with (args.out / "commands.jsonl").open("a") as f:
        f.write(json.dumps(dict(command=args.command, wall_seconds=elapsed)) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
