"""Stub Colab transport. The subject and labels use the real local evaluator."""

from pathlib import Path
import shutil

import pytest
import torch

from wsp import bank
from wsp.common import read, digest, write
from wsp.environment import Environment
from wsp.tasks import requests
from wsp.subject import Subject
from wsp.colab import Colab


@pytest.fixture(scope="module")
def subject():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield Subject(max_new_tokens=1, batch_size=16)
    finally:
        torch.set_num_threads(threads)


class Transport(Colab):
    def __init__(self, root, subject):
        self.root = root
        self.env = Environment(subject)
        self.calls = []
        self.fail_once = False
        self.corrupt = False

    def call(self, method, **payload):
        if method == "info":
            return dict(subject="mockhash", rendering="plain")
        assert method == "collect"
        self.calls.append([r["id"] for r in payload["requests"]])
        assert payload["out"].startswith("/content/bank-")
        payload["out"] = str(self.root / Path(payload["out"]).name)
        return self.env.call("collect", **payload)

    def download(self, remote, local):
        shutil.copytree(self.root / Path(remote).name, local)
        if self.fail_once and len(self.calls) == 2:
            self.fail_once = False
            raise TimeoutError("broken connection")
        if self.corrupt:
            rows = list(bank._records(local / "costs.jsonl"))
            rows[0]["label_cases"] = 0
            write(local / "costs.jsonl", rows, lines=True)
            manifest = read(local / "manifest.json")
            manifest["files"]["costs.jsonl"] = bank._checksum(local / "costs.jsonl")
            write(local / "manifest.json", manifest)


def test_remote_interruption_and_order(subject, tmp_path):
    env = Transport(tmp_path / "vm", subject)
    env.fail_once = True
    root = tmp_path / "result"
    draws = requests("train", per_task=1)[:3]

    def run():
        return bank.collect_remote(env, draws, root, rendering="plain", chunk_size=2, small=True)

    with pytest.raises(TimeoutError):
        run()
    assert not (root / "manifest.json").exists()
    assert (root / "shards/00000/receipt.json").exists()
    assert not (root / "shards/00002").exists()
    result = run()
    assert run() == result
    assert [len(x) for x in env.calls] == [2, 1, 1]
    assert env.calls[1] == env.calls[2]
    local = tmp_path / "local"
    expected = bank.collect(subject, draws, local, subject_id="mockhash:plain", small=True)
    assert result["hash"] == digest(expected)
    assert list(bank._records(root / "bank.jsonl")) == expected
    assert read(local / "design.json") == read(root / "design.json")
    for key in ("costs", "evaluation"):
        assert [x["request_id"] for x in bank._records(root / (key + ".jsonl"))] == [
            r.id for r in draws
        ]
    with pytest.raises(ValueError):
        bank.collect_remote(env, draws[::-1], root, rendering="plain", chunk_size=2, small=True)
    with (root / "costs.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="changed bank archive"):
        run()


def test_remote_rejects_invalid_audit(subject, tmp_path):
    env = Transport(tmp_path / "vm", subject)
    env.corrupt = True
    root = tmp_path / "result"
    with pytest.raises(ValueError, match="audit record"):
        bank.collect_remote(
            env, requests("train", per_task=1)[:1], root, rendering="plain", small=True
        )
    assert not (root / "manifest.json").exists() and not list((root / "shards").iterdir())


def test_cli_remote_collection(subject, tmp_path):
    pytest.importorskip("tinker")
    from wsp.cli import options, _collect
    from wsp.stages import bank_rows

    env = Transport(tmp_path / "vm", subject)
    root = tmp_path / "result"
    args = options().parse_args(["collect", "--session", "mock", "--out", str(root), "--small"])
    result = _collect(args, env)
    assert result["rows"] == 36
    assert len(bank_rows(root)) == 36
    assert _collect(args, env) == result and len(env.calls) == 1
    args.small = False
    with pytest.raises(ValueError, match="passing screen"):
        _collect(args, env)


def test_full_sizes_include_controls(subject, tmp_path, monkeypatch):
    # Exercise the production budgets and audit labels without a long decode.
    monkeypatch.setattr(subject, "generate", lambda cases, patch=None: [""] * len(cases))
    env = Transport(tmp_path / "vm", subject)
    root = tmp_path / "audit"
    result = bank.collect_remote(env, requests("train", per_task=1)[:1], root, rendering="plain")
    assert result["rows"] == 9
    assert len(read(root / "evaluation.jsonl")["controls"]) == 8
    cost = read(root / "costs.jsonl")
    assert cost["label_cases"] == 12 and cost["reward_cases"] == 640
