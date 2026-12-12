from dataclasses import asdict
from types import SimpleNamespace as Bag

import pytest
import torch
import tinker

from wsp import environment, stages
from wsp.interface import Budget, Kernel, Exceeded, Store, down
from wsp.rendering import ChatSubject
from wsp.subject import Subject
from wsp.tasks import requests
from wsp.tinker_backend import Backend, Config, Format, MINI, BASE, SMALL, play


@pytest.fixture(scope="module")
def subject():
    return Subject("tiny", batch_size=16, max_new_tokens=2)


def test_numerical_calculation_and_meter(subject):
    store = Store(subject, Budget())
    k = Kernel(store)
    program = f"""a=fetch('{down(1)}',0,32,0,6)
scale(1,largest(column_norms(a),1),0.5)"""
    p = k.run(program)
    assert subject.validate(p)
    assert store.budget.reads == 192 and store.budget.calls == 1
    ref = store.linked(1, 0)
    assert len(set(r["link"] for r in ref)) == 1
    assert store.budget.reads == 192 + 96
    assert k.run("dot([1,2],[3,4])") == 11
    q = k.run(f"""u=fetch('{down(1)}',0,32,0,1)
v=fetch('{down(1)}',0,1,0,1024)
rank_change('{down(1)}',u,v,0.1)""")
    assert subject.validate(q)
    with pytest.raises(ValueError):
        k.run("import sys")
    with pytest.raises(ValueError):
        k.run("a.__dict__")
    store.budget.reads = 4_000_000
    with pytest.raises(Exceeded):
        store.linked(0, 0)


def test_episode_isolation(subject):
    req = requests("dev")[0]
    env = environment.Environment(subject)
    obs = env.call("start", request=asdict(req), small=True)
    assert not set(obs).intersection({"decision", "score", "hidden", "answers", "seed"})
    reply = env.call("turn", action="scale(1,[0],0.5)", positions=30, generated=10)
    assert reply["observation"]["history"][0][1]["trial"] == 1
    done = env.call("turn", action="submit(1)", positions=50, generated=5)
    assert done["done"] and done["result"]["meter"]["calls"] == 1
    assert done["result"]["meter"]["trials"] == 1
    with pytest.raises(RuntimeError):
        env.call("turn", action="keep()", positions=1, generated=2)
    with pytest.raises(ValueError):
        env.call("start", request=asdict(req), training=True)
    for text in ["redirect(1,2,3,0.1)", "top(0,1,2,1)", "linked(0,1)"]:
        ep = environment.Episode(subject, req, track="task", small=True)
        ep.turn(text, 1, 1)
        assert not ep.budget.reads
    ep = environment.Episode(subject, req, small=True, seconds=-1)
    assert ep.turn("keep()", 1, 1)["result"]["decision"]["timeout"]
    ep = environment.Episode(subject, req, small=True)
    assert ep.turn("keep()", 4096, 1)["result"]["decision"]["status"] == "invalid"


def test_chat_changes_only_format(subject):
    class Trace:
        def generate(self, items):
            return items

    from wsp.tasks import panel

    cs = panel(requests("dev")[0], size=2)
    rendered = ChatSubject(Trace()).generate(cs)
    for a, b in zip(cs, rendered, strict=True):
        assert b.source == a.source and b.answer == a.answer and b.alternative == a.alternative
        assert a.prompt in b.prompt and b.prompt != a.prompt


@pytest.mark.parametrize("model", [BASE, SMALL, MINI])
def test_real_inkling_formats(model):
    fmt = Format(Config(model=model, allow_paid=True))
    row = dict(action="keep()", text="Improve lookup", accepted=True, split="train")
    x = fmt.for_forecast(row)
    assert fmt.decode(x["action_ids"]) == "keep()"
    assert fmt.decode(x["action_ids"][:1]) == ""
    ds, log = stages.ce_batch(fmt, [row], "sft")
    w = ds[0].loss_fn_inputs["weights"].to_torch()
    assert not w[: len(x["prefix_ids"]) - 1].any()
    assert w.sum().item() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        stages.ce_batch(fmt, [dict(row, accepted=False)], "sft")
    assert log["positions"] == len(x["prefix_ids"]) + len(x["action_ids"]) - 1


def test_packing_and_limits():
    with pytest.raises(ValueError):
        Config(model=SMALL)
    with pytest.raises(ValueError):
        Config(model="thinkingmachines/Inkling-2-Mini")
    a = list(stages.packed_order(list(range(100)), 42, 4, 10, [200] * 100, 4096))
    assert all(len(x) == 80 for x in a)
    assert set(a[0] + a[1]) == set(range(100))
    assert a == list(stages.packed_order(list(range(100)), 42, 4, 10, [200] * 100, 4096))
    b = Budget()
    b.submit()
    with pytest.raises(Exceeded):
        b.submit()


class Future:
    def __init__(self, x):
        self.x = x

    def result(self):
        return self.x


class Client:
    def __init__(self):
        self.steps = 0

    def save_state(self, name, **kwargs):
        return Future(Bag(path="tinker://test/weights/" + name))

    def save_weights_for_sampler(self, name, **kwargs):
        return Future(Bag(path="tinker://test/sampler_weights/" + name))

    def forward_backward(self, data, loss_fn):
        return Future(
            Bag(
                loss_fn_outputs=[
                    {
                        "logprobs": tinker.types.TensorData.from_torch(
                            -torch.ones(d.model_input.length)
                        )
                    }
                    for d in data
                ]
            )
        )

    def forward_backward_custom(self, data, callback):
        loss, metrics = callback(
            data, [torch.zeros((d.model_input.length, 2), requires_grad=True) for d in data]
        )
        loss.backward()
        return Future(Bag(metrics=metrics))

    def optim_step(self, params):
        self.steps += 1
        return Future(Bag(metrics={}))


class Service:
    def __init__(self):
        self.client = Client()

    def create_lora_training_client(self, **kwargs):
        assert kwargs["base_model"] == MINI and kwargs["rank"] == 8
        return Future(self.client)

    def create_training_client_from_state(self, path, **kwargs):
        assert "common" in path and kwargs["base_model"] == MINI
        return Future(self.client)


def test_paired_stages_and_restart(tmp_path):
    svc = Service()
    b = Backend(out=tmp_path, service=svc)
    rows = [
        dict(
            request_id="x",
            action="scale(1,[0],0.5)",
            text="Improve lookup",
            score=2.0,
            endpoints=[[0.0, 1.0]],
            accepted=True,
            split="train",
        ),
        dict(
            request_id="x",
            action="keep()",
            text="Improve lookup",
            score=0.0,
            endpoints=[[0.0, 0.0]],
            accepted=False,
            split="train",
        ),
    ]
    plan = stages.Schedule(seeds=(1,), warmup=1, cpt=1, sft=1, forecast=1, batch_size=1)
    probe = dict(passed=True, config=asdict(b.cfg))
    with pytest.raises(ValueError, match="pilot gate"):
        stages.train(b, rows, tmp_path, plan, probe=probe)
    with pytest.raises(ValueError, match="calibration"):
        stages.train(b, rows, tmp_path, plan, integration=True)
    data = stages.train(b, rows, tmp_path, plan, probe=probe, integration=True)
    assert svc.client.steps == 8 and len(data["seeds"]["1"]) == 3
    assert len({a["batch_order"] for a in data["seeds"]["1"].values()}) == 1
    assert stages.demonstrations(rows)[-1]["action"].startswith("submit(")
    b2 = Backend(out=tmp_path, service=svc)
    assert b2.totals() == b.totals()
    assert stages.train(b2, rows, tmp_path, plan, probe=probe, integration=True) == data
    assert svc.client.steps == 8
    with pytest.raises(ValueError, match="changed"):
        stages.train(b2, rows[::-1], tmp_path, plan, probe=probe, integration=True)


def test_policy_feedback_and_cleanup(subject):
    env = environment.Environment(subject)
    backend = Backend(service=Service())
    req = requests("dev")[0]

    def failed(*args):
        raise ConnectionError

    backend.sample = failed
    with pytest.raises(ConnectionError):
        play(backend, None, env, req, small=True)
    commands = iter(["unitnorm(1,0)", "scale(1,[0],0.5)", "submit(1)"])
    backend.sample = lambda *args: dict(action=next(commands), tokens=[4], stop="stop")
    result = play(backend, None, env, req, small=True)
    assert len(result["turns"]) == 3 and result["decision"]["valid"]
    assert result["meter"]["reads"] == 32 and result["meter"]["submitted"]


def test_exploratory_training_and_evaluation_scope(tmp_path, monkeypatch, subject):
    from wsp import cli
    from wsp.bank import _checksum, _records
    from wsp.common import digest, read, write

    # A reduced, pre-marker bank with a nonstandard margin panel.
    root, out = tmp_path / "bank", tmp_path / "fit"
    design = {"exploratory": True, "small": True, "sizes": {"margin": [3, 0, 2]}}
    rows = [
        dict(
            request_id=str(i),
            text="Lookup",
            action="keep()",
            accepted=False,
            score=i,
            endpoints=[[1.0, 2.0]] * 5,
            split="train",
            source="keep",
            trial=9,
        )
        for i in range(30)
    ]
    write(root / "design.json", design)
    write(root / "bank.jsonl", rows, lines=True)
    write(
        root / "manifest.json",
        {
            "design": digest(design),
            "rows": len(rows),
            "files": {"bank.jsonl": _checksum(root / "bank.jsonl")},
        },
    )
    svc = Service()
    b = Backend(out=out, service=svc)
    monkeypatch.setattr(cli, "Backend", lambda *args, **kwargs: b)
    args = cli.options().parse_args(
        [
            "train",
            "--bank",
            str(root),
            "--out",
            str(out),
            "--exploratory",
            "--warmup",
            "0",
            "--forecast",
            "1",
            "--sft",
            "0",
            "--seeds",
            "1",
            "2",
            "--arms",
            "effects",
            "--sequences",
            "1",
        ]
    )
    with pytest.raises(ValueError, match="calibration"):
        cli.run(args)
    assert svc.client.steps == 0
    write(out / "probe.json", {"passed": True, "config": asdict(b.cfg)})
    data = cli.run(args)
    assert svc.client.steps == 2 and data["exploratory"] and not data["integration"]
    assert data["target_layout"] == "skill_means_v1"
    assert read(out / "experiment.json")["exploratory"]
    ckpt = read(out / "1/effects/frozen.json")
    assert ckpt["exploratory"] and "/exploratory-" in ckpt["sampler"]
    with pytest.raises(ValueError, match="exploratory"):
        stages.train(b, rows, tmp_path / "blocked", starting_state=ckpt["state"])
    for mode, value in [("--training", str(out / "training.json")), ("--sampler", ckpt["sampler"])]:
        evaluate = cli.options().parse_args(
            [
                "evaluate",
                "--subject",
                "tiny",
                "--subject-id",
                "tiny",
                "--seconds",
                "10",
                "--split",
                "test",
                mode,
                value,
            ]
        )
        with pytest.raises(ValueError, match="exploratory"):
            cli._eval(evaluate, b, environment.Environment(subject))
    evaluate.split, evaluate.small, evaluate.out = "dev", True, tmp_path / "dev"
    b.sampler = lambda path: None
    b.sample = lambda *args: {"action": "keep()", "tokens": [4], "stop": "stop"}
    assert cli._eval(evaluate, b, environment.Environment(subject))["rows"] == 4
    assert all(r["exploratory"] for r in _records(evaluate.out / "scores.jsonl"))


def test_live_submission_syntax_and_invalid_turns(subject):
    req = requests("dev")[0]
    ep = environment.Episode(subject, req, small=True)
    # A truncated first sample still consumes a reply and a call.
    observation = ep.turn("", 10, 100)
    assert not observation["done"] and ep.budget.calls == 1
    reply = ep.turn("p = scale(1,[0],0.5)\nsubmit(p)", 50, 15)
    assert reply["done"] and reply["result"]["decision"]["valid"]
    assert reply["result"]["meter"]["trials"] == 1
    assert reply["result"]["meter"]["batches"] == 0
    ep = environment.Episode(subject, req, small=True)
    assert not ep.turn("scale(1,[0],0.5)", 10, 5)["done"]
    # A prefix cannot be discarded to evade the kernel.
    bad = ep.turn("import os\nsubmit(1)", 30, 10)
    assert bad["done"] and bad["result"]["decision"]["status"] == "invalid"


@pytest.mark.parametrize(
    "name",
    [
        "explore-132",
        "explore-132-10",
        "blind-repair",
        "exploratory-frozen-effects-1",
        "integration-frozen-direct-1",
        "online-123-policy_gradient-5",
    ],
)
def test_reserved_names_block_private_use_before_backend(name, tmp_path, monkeypatch):
    from wsp import cli

    monkeypatch.setattr(cli, "Backend", lambda *a, **kw: pytest.fail("unexpected client creation"))
    parser = cli.options()
    state = f"tinker://study/weights/{name}"
    with pytest.raises(ValueError, match="exploratory"):
        stages.train(None, [], tmp_path, starting_state=state)
    with pytest.raises(ValueError, match="exploratory"):
        cli.run(parser.parse_args(["train", "--bank", str(tmp_path), "--state", state]))
    sampler = f"tinker://study/sampler_weights/{name}"
    args = parser.parse_args(
        [
            "evaluate",
            "--subject",
            "tiny",
            "--subject-id",
            "tiny",
            "--seconds",
            "10",
            "--sampler",
            sampler,
        ]
    )
    assert cli._evaluation_sources(args)[2]
    for split in ("test", "replicate"):
        args.split = split
        with pytest.raises(ValueError, match="exploratory"):
            cli.run(args)


@pytest.mark.parametrize(
    "metadata",
    [
        {"study": "exploratory_repair"},
        {"study": "exploratory"},
        {"state": "tinker://study/weights/explore-9-5"},
        {"shared": "tinker://study/weights/blind-repair"},
        {"checkpoint": {"state": "tinker://study/weights/explore-2-1"}},
        {"pre_online": False},
    ],
)
def test_one_exploratory_parent_marks_whole_grid(metadata, tmp_path):
    from wsp import cli
    from wsp.common import write

    path = tmp_path / "training.json"
    args = Bag(training=path, sampler=None, seed=0, small=False, split="test")
    arms = {
        "direct": {"sampler": "tinker://model/sampler_weights/frozen-direct-1"},
        "effects": {"sampler": "tinker://model/sampler_weights/frozen-effects-1"},
    }
    write(path, {"seeds": {"1": arms}})
    assert not cli._evaluation_sources(args)[2]
    arms["effects"].update(metadata)
    write(path, {"seeds": {"1": arms}})
    with pytest.raises(ValueError, match="exploratory"):
        cli._evaluation_sources(args)
    args.split = "dev"
    assert cli._evaluation_sources(args)[2]


@pytest.mark.parametrize("resume", ["common", "phase", "frozen"])
def test_confirmatory_resume_rejects_exploratory_ancestors(tmp_path, resume):
    from wsp.common import write

    b = Backend(out=tmp_path, service=Service())
    rows = [
        {
            "split": "train",
            "request_id": "r",
            "text": "copy",
            "action": "keep()",
            "accepted": True,
            "score": 0.0,
            "endpoints": [],
        }
    ]
    pilot = {
        "model": b.cfg.model,
        "launch": True,
        "rendering": "plain",
        "gate": {"complete": True, "passed": True},
    }
    plan = stages.Schedule(seeds=(0,), arms=("direct",), warmup=0, forecast=0, sft=1)
    bad = "tinker://model/weights/blind-repair"
    write(tmp_path / "0/common.json", {"state": bad if resume == "common" else "common-0"})
    if resume == "phase":
        write(tmp_path / "0/direct/sft.json", {"updates": [{}], "checkpoint": bad})
    if resume == "frozen":
        write(tmp_path / "0/direct/frozen.json", {"state": bad, "sampler": "frozen-direct-0"})
    with pytest.raises(ValueError, match="exploratory|scope disagree"):
        stages.train(b, rows, tmp_path, plan, pilot=pilot)
    assert b.service.client.steps == 0


def test_restart_uses_latest_phase_only(tmp_path):
    from wsp.common import write

    svc = Service()
    b = Backend(out=tmp_path, service=svc)
    rows = [
        dict(
            request_id="x",
            action="keep()",
            text="Copy",
            score=0.0,
            endpoints=[[0.0, 1.0]],
            accepted=True,
            split="train",
        )
    ]
    plan = stages.Schedule(
        seeds=(1,), arms=("direct",), warmup=1, cpt=1, sft=1, forecast=1, batch_size=1
    )
    probe = dict(passed=True, config=asdict(b.cfg))
    write(tmp_path / "1/common.json", dict(state="expired"))
    mid = dict(positions=50, elapsed_seconds=1, batch_sha256="a")
    write(tmp_path / "1/direct/direct.json", dict(checkpoint="expired", updates=[mid]))
    write(tmp_path / "1/direct/sft.json", dict(checkpoint="current", updates=[mid]))

    def resume(path, **kwargs):
        assert path == "current"
        return Future(svc.client)

    svc.create_training_client_from_state_with_optimizer = resume
    report = stages.train(b, rows, tmp_path, plan, probe=probe, integration=True)
    assert report["seeds"]["1"]["direct"]["positions"] == 100
    assert svc.client.steps == 0


def test_pinned_subject():
    from wsp.remote import checked_subject

    assert checked_subject(None, None, None)[0] == "Qwen/Qwen3-0.6B"
    assert checked_subject("org/subject", "a" * 40, "b" * 64)[2] == "b" * 64
    for repo, rev in [("org/subject", "main"), ("../subject", "a" * 40), ("", "")]:
        with pytest.raises(ValueError):
            checked_subject(repo, rev, "b" * 64)
