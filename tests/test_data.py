import os
from collections import Counter
from itertools import product

import pytest

from wsp.openwsp import Meter, Rights, agent, normalized, report, verify
from wsp.scoring import exact, score
from wsp.stats import (
    lineages,
    lock_power,
    match_budget,
    paired_sources,
    pilot_gate,
    primary,
    required_lineages,
    select_agent,
    time_limit,
)
from wsp.tasks import (
    HELD_OUT,
    KINDS,
    TASKS,
    check_sources,
    panel,
    panels,
    requests,
    swap,
)


def test_generators():
    dev = requests()
    assert Counter(r.task for r in dev) == {k: 8 for k in TASKS}
    assert dev == requests() and swap(swap(dev[0])) == dev[0]
    assert (
        check_sources(
            requests("train", per_task=1)
            + requests("dev", per_task=1)
            + requests("ood", per_task=1, tasks=TASKS + HELD_OUT),
            KINDS,
        )
        > 0
    )
    with pytest.raises(ValueError):
        requests("train", tasks=HELD_OUT)
    for r in dev:
        x = panel(r, "practice", 4)
        assert x[2:] == panel(r, "practice", 2, offset=2)
        for case in x:
            assert exact(case, " " + case.answer) and not exact(case, case.alternative)
            assert not exact(case, case.answer + ".")
            if r.task == "carry":
                import re

                a, b = map(int, re.findall(r"\d+", case.prompt))
                assert a + b == int(case.answer) and a % 10 + b % 10 >= 10
    assert [len(v) for v in panels(dev[0]).values()] == [128, 256, 256]
    assert [len(v) for v in panels(dev[0], "fresh").values()] == [128, 2048, 2048]


def test_score():
    stock = dict(target=[True] * 40 + [False] * 60, ordinary=[True] * 256, protected=[True] * 256)
    edit = dict(
        target=[True] * 55 + [False] * 45,
        ordinary=[False] * 2 + [True] * 254,
        protected=[False] * 5 + [True] * 251,
    )
    assert score(stock, edit)["score"] == 15
    assert score(stock, dict(edit, target=[True] * 30 + [False] * 70))["score"] == -10
    for k, i in (("ordinary", 2), ("protected", 5)):
        edit[k][i] = False
        assert score(stock, edit)["score"] == -40 and score(stock, edit)["delta"] == 15
        edit[k][i] = True
    assert score(stock, status="keep")["score"] == 0
    assert score(stock, status="timeout")["score"] == -40
    with pytest.raises(ValueError):
        score(stock, dict(edit, target=[False]))
    assert paired_sources(["a", "a", "b"], [1, 1, 0], [0, 1, 1])["estimate"] == 25


def test_pilot():
    rows = [dict(task=t, search=5, random=2, no_change=0) for t in TASKS for _ in range(8)]
    assert pilot_gate(rows)["passed"] and not pilot_gate(rows[1:])["passed"]
    assert not pilot_gate([dict(rows[0], exploratory=True), *rows[1:]])["passed"]
    for r in rows[:4]:
        r.update(search=-50, random=-54)
    assert not pilot_gate(rows)["passed"]
    assert match_budget([dict(tokens=100, work=v) for v in [100, 105]])["matched"]
    assert time_limit([1] * 10) == 2
    assert (
        select_agent(
            [
                dict(split="dev", request=0, cost=c, agent=k, score=c)
                for k, c in zip("abc", [1, 2, 3])
            ],
            2,
        )["agent"]
        == "b"
    )


def _rows(split, subjects):
    return [
        dict(split=split, subject=s, seed=i, arm=arm, score=v, request=f"{split}-{t}-{q}", task=t)
        for s, i, t, q, (arm, v) in product(
            subjects, range(3), TASKS, range(8), [("effects", 9), ("direct", 2), ("endpoints", 4)]
        )
    ]


def test_power(tmp_path):
    assert required_lineages(10) == 34
    base = [
        dict(id="m", parents=["a", "b"]),
        dict(id="a", split="test"),
        dict(id="b", split="test"),
    ]
    assert len(set(lineages(base).values())) == 1
    with pytest.raises(ValueError):
        lineages([*base[:2], dict(id="b", split="dev")])
    manifest = [dict(id=k, split="dev" if k in "ab" else "test") for k in "abcde"]
    manifest[-1]["parents"] = ["d"]
    plan = lock_power(_rows("dev", "ab"), manifest, tmp_path / "plan.json")
    dev = _rows("dev", "ab")
    dev[0]["exploratory"] = True
    with pytest.raises(ValueError, match="exploratory"):
        lock_power(dev, manifest, tmp_path / "exploratory.json")
    rows = _rows("test", "cde")
    with pytest.raises(ValueError, match="exploratory"):
        primary([dict(rows[0], exploratory=True), *rows[1:]], plan)
    result = primary(rows, plan)
    assert result["effects_minus_direct"]["at_least_five"]
    assert result["effects_minus_direct"]["n"] == 2
    assert result["effects_minus_endpoints"]["advance"]
    assert not result["effects_minus_endpoints"]["at_least_five"]
    assert primary(_rows("test", "c"), plan)["case_studies_only"]
    with pytest.raises(ValueError):
        primary(rows[1:], plan)
    with pytest.raises(ValueError):
        primary(rows, dict(plan, required=1))


def test_text_only():
    task = dict(access="weights", levels=["weights", "internals"], budget=10, write=False)
    rights = Rights.from_task(task, "weights")
    with pytest.raises(ValueError):
        Meter(rights).accept('```forward\n{"type":"generate"}\n```')
    with pytest.raises(ValueError):
        Meter(Rights.from_task(task, "internals")).accept(
            '```forward\n{"type":"internals","layers":[1]}\n```'
        )
    with pytest.raises(ValueError):
        Meter(Rights.from_task(task, "weights", control=True)).accept("```python\nprint(0)\n```")

    class Reader:
        def generate(self, row, max_new_tokens):
            if not row["slices"]:
                return "```python\nprint(0)\n```"
            assert row["slices"][0]["values"] == [1, 2]
            return '```answer\n{"p":0.5}\n```'

    def exchange(text):
        return 'SLICE {"values":[1,2],"layer":0,"role":"up","offset":0,"link":0}'

    assert "answer" in agent(Reader(), "Question", rights, exchange)
    assert normalized(0.75, 0.5) == 50 and normalized(0.25, 0.5) == 0


def test_public_release():
    if not (path := os.environ.get("OPENWSP_RELEASE")):
        pytest.skip(
            "set OPENWSP_RELEASE to the pinned practice checkout to verify published indices"
        )
    result = verify(path)
    assert result["groups"] == dict(read=43, edit=31, skill=94)
    rows = [
        dict(item="P1_merge_ramp_2", level="weights", answer={}, cost_usd=0),
        dict(item="K_c4__open", level="full", quality=0.5, cost_usd=1),
    ]
    output = report(path, rows)
    assert output["subset"]["mean"] == 25 and output["full_index"] is None


def test_tools_track_is_separate(tmp_path):
    from wsp.stats import tools_analysis

    manifest = [dict(id=k, split="dev" if k in "ab" else "test") for k in "abcd"]
    dev = [dict(r, system="tools") for r in _rows("dev", "ab")]
    test = [dict(r, system="tools") for r in _rows("test", "cd")]
    plan = lock_power(dev, manifest, tmp_path / "tools.json", system="tools")
    result = tools_analysis(test, plan)
    assert not result["primary"] and result["system"] == "tools"
    assert result["effects_minus_direct"]["at_least_five"]
    with pytest.raises(ValueError):
        primary(test, plan)
    with pytest.raises(ValueError):
        lock_power(dev, manifest, tmp_path / "hybrid.json")
    with pytest.raises(ValueError):
        tools_analysis(_rows("test", "cd"), plan)
    test[0]["system"] = "hybrid"
    with pytest.raises(ValueError):
        tools_analysis(test, plan)


def test_tinker_passthrough_offline(monkeypatch):
    from types import SimpleNamespace
    import sys
    from wsp.openwsp import TinkerTextReader

    calls = []

    class FakeBackend:
        def __init__(self, cfg):
            self.cfg = cfg
            self.fmt = SimpleNamespace(prompt=lambda text: [ord(x) for x in text])

        def sampler(self, path):
            return "loaded-" + path

        def sample(self, *args):
            calls.append(args)
            return {"action": "one block"}

    stub = SimpleNamespace(Backend=FakeBackend, Config=lambda: SimpleNamespace(context=4096))
    monkeypatch.setitem(sys.modules, "wsp.tinker_backend", stub)
    reader = TinkerTextReader("snapshot")
    assert reader.generate({"text": "a", "slices": [{"values": [42]}]}, 64) == "one block"
    assert calls == [("loaded-snapshot", [97], 64, 0, 0.0)]
    with pytest.raises(ValueError):
        reader.generate({"text": "a" * 4096}, 64)
