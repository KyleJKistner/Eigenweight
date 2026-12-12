"""Workflow commands. The Tinker backend is the default for all programmer work."""

from __future__ import annotations
import argparse
import contextlib
from dataclasses import asdict
import json
from pathlib import Path

from .common import digest, lock, read, write
from .panels import PILOT_SEED, QWEN_SHA
from .stages import nonconfirmatory
from .tasks import TASKS, requests
from .tinker_backend import Backend, Config, MINI, play


@contextlib.contextmanager
def environment(args):
    if args.session:
        from .colab import Colab

        client = Colab(args.session)
        if args.command != "deploy":
            client.call("rendering", chat=args.chat)
        yield client
    else:
        from .environment import Environment
        from .verifier import Verifier

        if not args.subject:
            raise ValueError("provide --session NAME or --subject PATH")
        with Verifier(
            args.subject, device=args.device, batch_size=args.batch_size, max_new_tokens=8
        ) as v:
            from .rendering import ChatSubject

            yield Environment(ChatSubject(v) if args.chat else v)


def options():
    p = argparse.ArgumentParser(description="Eigenweight experiment driver")
    sub = p.add_subparsers(dest="command", required=True)
    for name in (
        "deploy",
        "pilot",
        "collect",
        "probe",
        "train",
        "evaluate",
        "online",
        "integration",
        "prepare",
    ):
        q = sub.add_parser(name)
        q.add_argument("--out", type=Path, default=Path("runs") / name)
        if name not in ("deploy", "collect"):
            q.add_argument("--model", default=MINI)
            q.add_argument("--allow-paid", action="store_true")
            q.add_argument("--lr", type=float, default=1e-4)
            q.add_argument("--effort", type=float, default=0.35)
            q.add_argument("--max-tokens", type=int, default=1024)
            q.add_argument("--ttl", type=int, default=86400)
        if name in ("deploy", "pilot", "collect", "evaluate", "online", "integration"):
            q.add_argument("--session", required=name == "deploy")
            q.add_argument(
                "--chat", action="store_true", help="apply the Qwen non-thinking chat template"
            )
            q.add_argument("--subject")
            q.add_argument("--device", default="cpu")
            q.add_argument("--batch-size", type=int, default=64)
            q.add_argument("--small", action="store_true")
            q.add_argument("--seed", type=int, default=PILOT_SEED if name == "pilot" else 773)
            q.add_argument("--per-task", type=int)
        if name in ("train", "prepare", "integration"):
            q.add_argument("--bank", type=Path, required=True)
            q.add_argument("--pilot", type=Path)
            q.add_argument("--probe", type=Path)
            q.add_argument("--state")
            q.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
            q.add_argument("--arms", nargs="+", default=["direct", "effects", "endpoints"])
            q.add_argument("--cpt", type=int, default=0)
            q.add_argument("--warmup", type=int, default=50)
            q.add_argument("--forecast", type=int, default=1000)
            q.add_argument("--sft", type=int, default=250)
            q.add_argument("--sequences", type=int, default=4)
        if name in ("online", "evaluate"):
            q.add_argument("--seconds", type=float, required=True)
        if name == "online":
            q.add_argument("--state", required=True)
            q.add_argument("--updates", type=int, required=True)
            q.add_argument("--group-size", type=int, default=4)
        if name == "evaluate":
            q.add_argument("--sampler")
            q.add_argument("--training", type=Path)
            q.add_argument("--split", default="dev", choices=["dev", "test", "replicate", "ood"])
            q.add_argument("--power-plan", type=Path)
            q.add_argument("--track", default="tools", choices=["task", "static", "tools"])
            q.add_argument("--subject-id", required=True)
            q.add_argument("--finalist", action="store_true")
            q.add_argument("--swap", action="store_true")
        if name == "deploy":
            q.add_argument("--repo", help="public Hugging Face subject repo")
            q.add_argument("--revision", help="40-character commit of the subject")
            q.add_argument("--sha256", help="expected safetensors fingerprint")
        if name == "collect":
            q.add_argument("--subject-id")
            q.add_argument("--pilot", type=Path)
        if name in ("collect", "train"):
            q.add_argument(
                "--exploratory",
                action="store_true",
                help="allow exploratory work without a passing pilot, excluded from confirmation",
            )
        if name == "probe":
            q.add_argument("--steps", type=int, default=4)
        if name == "pilot":
            q.add_argument("--controls", type=Path)
    return p


def draw_count(a, full=8):
    return a.per_task or (1 if a.small else full)


def _pilot(a, b, env):
    from .pilot import sample_pilot, code_control, report
    from .colab import Colab

    n = draw_count(a)
    lock(
        a.out / "design.json",
        dict(
            chat=a.chat,
            small=a.small,
            seed=a.seed,
            per_task=n,
            model=asdict(b.cfg),
            subject=a.subject or QWEN_SHA,
        ),
    )
    samples = sample_pilot(b, a.out / "programs", a.seed, n)
    folder = a.controls or a.out / "controls"
    draws = requests("dev", a.seed, n)
    if isinstance(env, Colab):
        remote = (
            "/content/pilot-"
            + str(a.seed)
            + ("-small" if a.small else "")
            + ("-chat" if a.chat else "")
        )
        config = env.call("info")
        if config["subject"] != QWEN_SHA:
            raise ValueError("pilot requires pinned Qwen3-0.6B")
        env.call("controls", out=remote, seed=a.seed, per_task=n, small=a.small)
        env.call("pilot_code", folder=remote, samples=samples)
        if not (folder / "code.json").exists():
            env.download(remote, folder)
        coded = read(folder / "code.json")
        if digest([r["sample"] for r in coded]) != digest(samples):
            raise ValueError("programs changed. Use a new output folder")
    else:
        from .panels import QWEN_SHA as expected
        import hashlib

        if not a.small:
            with (Path(a.subject) / "model.safetensors").open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError("full pilot requires pinned Qwen3-0.6B")
        lock(folder / "design.json", dict(requests=draws, model=a.subject, small=a.small))
        coded = []
        for r, s in zip(draws, samples, strict=True):
            dest = folder / (r.id + ".json")
            if not dest.exists():
                write(dest, env.call("control", request=asdict(r), small=a.small), immutable=True)
            coded.append(code_control(env.subject, r, s, read(dest)))
        write(folder / "code.json", coded)
    result = report([read(folder / (r.id + ".json")) for r in draws], coded)
    result.update(
        model=b.cfg.model,
        usage=b.totals(),
        rendering="chat" if a.chat else "plain",
        seed=a.seed,
        subject=QWEN_SHA if not a.small else "smoke",
    )
    write(a.out / "pilot.json", result)
    return {k: result[k] for k in ("gate", "launch", "summary", "private_seconds")}


def _collect(a, env):
    from .bank import collect_remote
    from .colab import Colab

    n = draw_count(a, 256)
    rendering = "chat" if a.chat else "plain"
    if not a.small and not a.exploratory:
        pilot = read(a.pilot) if a.pilot else {}
        if nonconfirmatory(pilot) or not (
            pilot.get("launch") and pilot.get("rendering") == rendering
        ):
            raise ValueError(
                "confirmatory collection requires a passing screen or use --exploratory"
            )
    draws = requests("train", a.seed, n)
    if isinstance(env, Colab):
        return collect_remote(
            env, draws, a.out, rendering=rendering, small=a.small, exploratory=a.exploratory
        )
    return env.call(
        "collect",
        requests=[asdict(r) for r in draws],
        subject_id=(a.subject_id or a.subject) + ":" + rendering,
        out=str(a.out),
        small=a.small,
        exploratory=a.exploratory,
    )


def _evaluation_sources(a):
    """Check all arms before opening a subject session or sampling any requests."""
    if a.small and a.split in ("test", "replicate"):
        raise ValueError("use development draws for smoke evaluations")
    if a.training and a.sampler:
        raise ValueError("choose a single sampler or paired training report")
    runs = read(a.training) if a.training else {}
    grid = runs.get("seeds", {str(a.seed): {"single": {"sampler": a.sampler}}})
    exploratory = nonconfirmatory(runs) or any(
        nonconfirmatory(ckpt) for arms in grid.values() for ckpt in arms.values()
    )
    if exploratory and a.split in ("test", "replicate"):
        raise ValueError("exploratory checkpoints cannot enter confirmatory evaluation")
    if a.training and not runs.get("seeds"):
        raise ValueError("expected a paired training report, use --sampler for a single checkpoint")
    return runs, grid, exploratory


def _eval(a, b, env, *, sources=None):
    from .tasks import swap, HELD_OUT
    from .stats import lineages
    from .colab import Colab
    from .rendering import fingerprint

    runs, grid, exploratory = sources or _evaluation_sources(a)
    if isinstance(env, Colab):
        machine = env.call("info")
        weight_hash = machine["subject"]
    else:
        weight_hash = fingerprint(a.subject)
        machine = {k: v for k, v in env.subject.spec.items() if k != "model_path"}
    if a.split in ("test", "replicate") and not a.small:
        if not a.power_plan:
            raise ValueError("lock lineages and power before private tests")
        power = read(a.power_plan)
        if nonconfirmatory(power):
            raise ValueError("exploratory plan cannot authorize private tests")
        if power["checksum"] != digest({k: v for k, v in power.items() if k != "checksum"}):
            raise ValueError("changed plan")
        lineages(power["manifest"])
        if power.get("system") != "tools" or not any(
            r["id"] == a.subject_id and r.get("split") == a.split and r.get("sha256") == weight_hash
            for r in power["manifest"]
        ):
            raise ValueError("unregistered lineage")
    if runs and (runs.get("integration") and not a.small or runs["model"] != b.cfg.model):
        raise ValueError("model mismatch or integration-only checkpoint")
    draws = requests(
        a.split, a.seed, draw_count(a), TASKS + HELD_OUT if a.split == "ood" else TASKS
    )
    if a.swap:
        draws = list(map(swap, draws))
    budget = dict(
        seconds=a.seconds,
        chat=a.chat,
        track=a.track,
        small=a.small,
        finalist=a.finalist,
        max_tokens=a.max_tokens,
        effort=a.effort,
    )
    lock(
        a.out / "design.json",
        dict(
            grid=grid,
            exploratory=exploratory,
            draws=draws,
            subject=a.subject_id,
            subject_sha256=weight_hash,
            machine=machine,
            programmer=asdict(b.cfg),
            **budget,
        ),
    )
    rows = []
    for seed, arms in grid.items():
        for arm, ckpt in arms.items():
            sampler = b.sampler(ckpt["sampler"])
            for r in draws:
                path = a.out / seed / arm / (r.id + ".json")
                if not path.exists():
                    result = play(
                        b,
                        sampler,
                        env,
                        r,
                        seconds=a.seconds,
                        small=a.small,
                        track=a.track,
                        seed=int(seed),
                        finalist=a.finalist,
                        reload=not a.small,
                    )
                    write(path, result, immutable=True)
                entry = read(path)
                rows.append(
                    dict(
                        system=a.track,
                        exploratory=exploratory,
                        split="smoke" if a.small else a.split,
                        subject=a.subject_id,
                        subject_sha256=weight_hash,
                        request=r.id,
                        task=r.task,
                        seed=int(seed),
                        arm=arm,
                        data_order=ckpt.get("batch_order"),
                        budget_hash=digest(budget),
                        warmup_hash=digest(ckpt.get("shared")),
                        score=entry["decision"]["score"],
                        first=entry["first"]["score"],
                        usage=entry["usage"],
                        cases=entry["cases"],
                        executions=entry["executions"],
                        wall_seconds=entry["total_seconds"],
                        evaluation_seconds=entry["evaluation_seconds"],
                        practice_seconds=entry["meter"]["practice_seconds"],
                        reads=entry["meter"]["reads"],
                        trials=entry["meter"]["trials"],
                        decision=entry["decision"],
                    )
                )
    write(a.out / "scores.jsonl", rows, lines=True)
    return dict(rows=len(rows), usage=b.totals())


def run(a):
    cmd = a.command
    if cmd == "deploy":
        with environment(a) as env:
            env.deploy(batch_size=a.batch_size, repo=a.repo, revision=a.revision, sha256=a.sha256)
            return env.call("info")
    if cmd == "collect":
        with environment(a) as env:
            return _collect(a, env)
    cfg = Config(
        model=a.model,
        lr=a.lr,
        effort=a.effort,
        max_tokens=a.max_tokens,
        allow_paid=a.allow_paid,
        ttl=a.ttl,
    )
    if cmd in ("train", "prepare", "integration"):
        from .stages import Schedule, train, bank_rows, ce_batch
        from .forecast import forecast_stats, forecast_batch
        from .tinker_backend import Format

        if cmd == "train" and not a.exploratory and nonconfirmatory(a.state):
            raise ValueError("exploratory checkpoint cannot enter confirmatory training")
        rows = bank_rows(a.bank)
        if cmd == "prepare":
            f = Format(cfg)
            stats = forecast_stats(rows)
            from .stages import _lengths, demonstrations

            values = [f.for_forecast(r) for r in rows]
            _, _, ledger = forecast_batch(f.tokenizer, values[:4], stats)
            accepted = demonstrations(rows)
            if not accepted:
                raise ValueError("no verified imitation examples")
            lengths = _lengths(f, values, "direct", stats)
            if max(lengths) > cfg.context:
                raise ValueError("forecast over context")
            ledger["max_length"] = max(lengths)
            ledger["max_sft_length"] = max(_lengths(f, accepted, "sft", stats))
            return dict(
                training_rows=len(rows),
                forecast=ledger,
                sft=ce_batch(f, accepted[:4], "sft")[1] if accepted else None,
            )
        testing = cmd == "integration"
        exploratory = cmd == "train" and a.exploratory
        if not (testing or exploratory):
            design = read(a.bank / "design.json")
            if nonconfirmatory(design):
                raise ValueError("exploratory banks cannot enter confirmatory training")
            if design["small"]:
                raise ValueError("reduced bank requires --exploratory or integration")
            if not a.pilot or not design["subject_id"].endswith(":" + read(a.pilot)["rendering"]):
                raise ValueError("pilot and training subject rendering must match")
        plan = (
            Schedule(
                seeds=(0,),
                arms=("effects",),
                cpt=1,
                warmup=1,
                forecast=1,
                sft=1,
                batch_size=2,
                pack=False,
            )
            if testing
            else Schedule(
                seeds=tuple(a.seeds),
                arms=tuple(a.arms),
                cpt=a.cpt,
                warmup=a.warmup,
                forecast=a.forecast,
                sft=a.sft,
                batch_size=a.sequences,
            )
        )
        probe_path = a.probe or a.out / "probe.json"
        if plan.forecast and not testing and not probe_path.is_file():
            raise ValueError("forecasting requires a passing calibration report via --probe")
        b = Backend(cfg, out=a.out)
        probe = read(probe_path) if probe_path.exists() else b.probe() if testing else None
        result = train(
            b,
            rows,
            a.out,
            plan,
            pilot=read(a.pilot) if a.pilot else None,
            probe=probe,
            integration=testing,
            exploratory=exploratory,
            starting_state=a.state,
        )
        if testing:
            sampler = b.sampler(result["seeds"]["0"]["effects"]["sampler"])
            with environment(a) as env:
                trial = play(
                    b, sampler, env, requests("dev", a.seed, 1)[0], small=True, trial_cap=1
                )
                write(a.out / "episode.json", trial)
                result.update(decision=trial["decision"], usage=b.totals())
        return result
    sources = _evaluation_sources(a) if cmd == "evaluate" else None
    b = Backend(cfg, out=a.out)
    if cmd == "probe":
        result = b.probe(a.steps)
        return {k: result[k] for k in ("model", "losses", "passed", "usage")}
    with environment(a) as env:
        if cmd == "pilot":
            return _pilot(a, b, env)
        if cmd == "evaluate":
            return _eval(a, b, env, sources=sources)
        if cmd == "online":
            from .online import online_compare

            return online_compare(
                a.state,
                env,
                b,
                a.out,
                updates=a.updates,
                seed=a.seed,
                group_size=a.group_size,
                small=a.small,
                seconds=a.seconds,
            )
    raise ValueError(cmd)


def main():
    import time

    args = options().parse_args()
    start = time.monotonic()
    result = run(args)
    result["command_seconds"] = time.monotonic() - start
    if args.command not in ("deploy", "prepare"):
        with (args.out / "commands.jsonl").open("a") as f:
            f.write(
                json.dumps({"command": args.command, "wall_seconds": result["command_seconds"]})
                + "\n"
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
