from wsp.controls import control
from wsp.interface import Budget, Store, down
from wsp.patches import InvalidPatch
from wsp.proposals import fixed
from wsp.tasks import panels, requests


class SubjectFixture:
    """Known practice and contrary hidden outcomes expose selection leakage."""

    def __init__(self, req):
        self.patches = fixed(Store(self, Budget()), req)
        self.stock_practice = panels(req, "practice")["target"][0].source
        self.abstain = False
        self.reject_match = False
        self.events = []

    def shapes(self):
        return {down(i): (2, 256) for i in range(6)}

    def read(self, name, a, b, c, d):
        return [[0.1] * (d - c) for _ in range(b - a)]

    def validate(self, patch):
        if patch == self.patches[1] or (self.reject_match and patch not in self.patches):
            raise InvalidPatch("audit rejected")
        return {"ok": True}

    def generate(self, cases, patch=None):
        trial = self.patches.index(patch) if patch in self.patches else -1
        practice = cases[0].source == self.stock_practice
        self.events.append((practice, trial))
        if practice:
            # Trial four has the largest gain but violates a guard.
            correct = 1 if self.abstain else {0: 2, 2: 3, 3: 6, 4: 3}.get(trial, 1)
        else:
            correct = {0: 7, 2: 0}.get(trial, 1)
        return [
            case.answer
            if i < correct or (i >= 8 and not (trial == 3 and i == 8))
            else case.alternative
            for i, case in enumerate(cases)
        ]


def test_fixed_screen_preserves_draws_and_uses_only_practice():
    req = requests()[0]
    model = SubjectFixture(req)
    result = control(model, req, small=True)
    assert result["request"] == req.id
    assert result["patches"]["search"] == model.patches[2]  # earlier of two ties
    assert result["patches"]["first"] == model.patches[0]
    assert result["search"]["score"] < 0 < result["first"]["score"]
    random = result["patches"]["random"][0]
    reference = model.patches[2][0]
    assert random["name"] == reference["name"]
    assert random["columns"] != reference["columns"]
    assert len(random["columns"]) == len(reference["columns"])
    assert len(result["logs"]["trials"]) == 8
    assert result["logs"]["trials"][1]["failure"] == "audit rejected"
    assert result["costs"]["search_budget"]["trials"] == 8
    assert result["costs"]["search_budget"]["batches"] == 7
    assert result["costs"]["subject_cases"] == len(model.events) * 16
    assert [p for p, _ in model.events] == [True] * 8 + [False] * 4


def test_abstention_still_matches_and_keeps_invalid_random_submission():
    req = requests()[0]
    model = SubjectFixture(req)
    model.abstain = True
    model.reject_match = True
    result = control(model, req, small=True)
    assert result["no_change"] == result["search"] == result["first"]
    assert result["random"]["score"] == -12.5
    assert result["logs"]["matched"]["reference"] == 1
    assert result["logs"]["matched"]["failure"] == "audit rejected"
    assert result["costs"]["hidden_cases"] == 16
