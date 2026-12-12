import json
from dataclasses import asdict

import pytest
import torch

from wsp.interface import scale
from wsp.mechanisms import Decoder, _evidence, operations, recovery, teach, transfer
from wsp.subject import Subject
from wsp.tasks import Case, requests


def test_compensatory_evidence():
    cases = [Case("Probe", "a", "x", f"p{i}") for i in range(3)]
    values = {
        "m": [4] * 3,
        "a": [2] * 3,
        "b": [3] * 3,
        "c": [1] * 3,
        "j": [-1] * 3,
        "answers": {"m": "aaa", "a": "aaa", "c": "xxa", "j": "xxa", "rescue": "axa"},
    }
    result, eligible = _evidence(cases, values)
    assert result["response_benefit"] == 1 and result["dependence"] == 2
    assert eligible.tolist() == [True, True, False]
    assert result["evidence"] == ["p0"] and result["rescued"] == 1


def test_mechanism_smoke():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        r = requests("test", per_task=1)[0]
        train = requests("train", per_task=1, tasks=("lookup",))
        source = Subject(seed=1, max_new_tokens=1)
        target = Subject(seed=2, max_new_tokens=1)

        def policy(text, store):
            assert r.id not in text
            return scale(1, [1 if "from P," in text else 2], 0.9)

        sizes = (2, 1, 1)
        rr = recovery(target, r, policy, sizes=sizes, discovery_size=2)
        assert rr["distinct"] and not rr["forward_and_reverse"]
        assert rr["assigned"]["opportunities"] == 2 * rr["eligible"]
        assert rr["probes"]["A"]["control"]["n"] == 2
        op = operations(target, r, policy, sizes=sizes)
        assert set(op) == {"deletion", "restoration", "redirection", "addition", "composition"}
        assert op["restoration"]["start"] and op["addition"]["margin_rmse"] >= 0
        rows = teach(source, train, sizes=sizes)
        decoder = Decoder.fit(rows)
        tr = transfer(source, target, r, policy, decoder, sizes=sizes)
        assert tr["literal_error"] is None and len(tr["sketch"]["vector"]) == 36
        json.dumps([rr, op, tr, asdict(decoder)], allow_nan=False)
        with pytest.raises(ValueError):
            transfer(source, source, r, policy, decoder, sizes=sizes)
        with pytest.raises(ValueError):
            Decoder.fit([dict(rows[0], split="dev")])
        with pytest.raises(ValueError):
            teach(source, [r], sizes=sizes)
    finally:
        torch.set_num_threads(threads)


def test_redirect_metered():
    from wsp.interface import Budget, Kernel, Store, down

    subject = Subject(seed=3)
    store = Store(subject, Budget())
    kernel = Kernel(store)
    before = subject.tensor(down(1))
    patch = kernel.run("redirect(1,2,17,0.5)")
    assert store.budget.reads == 2 * before.size(0)
    with subject.applied(patch):
        edited = subject.tensor(down(1))
        assert torch.allclose(edited[:, 2], (before[:, 2] + before[:, 17]) / 2)
        assert torch.equal(edited[:, 17], before[:, 17])
    with pytest.raises(ValueError):
        kernel.run("redirect(1,2,2,0.5)")


def test_reverse_on_same_sources():
    """Known causal truth table, independent of neural fixture accuracy."""
    from wsp.interface import down

    class TruthTable:
        def __init__(self):
            self.ids = []

        def shapes(self):
            return {down(i): (2, 128) for i in range(3)}

        def validate(self, p):
            return {}

        def read(self, *args):
            return [[1.0], [1.0]]

        def discover(self, cases, early, layer, k):
            self.ids.append(early)
            return [len(self.ids)]

        def paired(self, cases, early, late):
            matches = late[0]["columns"] == [self.ids.index(early) + 1]
            labels = [c.answer for c in cases]
            wrong = [""] * len(cases) if matches else labels
            return {
                "answers": dict(m=labels, a=labels, b=labels, j=wrong, c=wrong, rescue=labels),
                **{k: [0] * len(cases) for k in ("m", "a", "b", "j", "c", "rescue")},
            }

        def generate(self, cases, patch=None):
            return [c.answer for c in cases]

        def generate_response(self, cases, early, late, mode, patch):
            loses = mode == "c" or patch == late
            return ["" if loses else c.answer for c in cases]

        def materialize(self, patch):
            return patch

    def policy(text, store):
        return scale(2, [1 if "from A," in text else 2], 0.0)

    result = recovery(TruthTable(), requests("test")[0], policy, sizes=(4, 1, 1))
    assert result["forward_and_reverse"]
    assert result["assigned"]["bidirectional_cases"] == 4
    assert result["shuffled"]["rate"] == 0 and result["fixed"]["rate"] == 0.5
    assert result["probes"]["A"]["late"]["rescued"] == 4
    assert result["probes"]["A"]["control"]["rescued"] == 0
