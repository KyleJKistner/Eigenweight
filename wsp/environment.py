"""Subject-side API. Only observations flow to the sampling policy."""

from __future__ import annotations

import ast
import time
from pathlib import Path

from .common import canonical, digest
from .interface import Budget, Exceeded, Kernel, Store
from .panels import evaluate
from .scoring import exact, score
from .tasks import Request, panels, NAMES
from .patches import InvalidPatch

TOOLS = """Write a bounded Python program to edit a frozen model. Answer with code alone.
The last expression is the result. Positional arguments only. No imports or loops.
Use + - * / and assignments. All reads count. Available functions:
fetch(name,r0,r1,c0,c1), summary(name,r0,r1,c0,c1), linked(layer,unit),
mean(x), norm(x), normalize(x), dot(a,b), matmul(a,b), transpose(x), subtract(a,b),
row_norms(x), column_norms(x), largest(x,k) returning flat indices,
rank_change(name,left,right,alpha) adds alpha * left @ right to a named matrix,
unitnorm(layer,index), top(layer,start,count,k) for top k outgoing norms,
redirect(layer,src,dst,fraction) routes src toward dst,
units(start,count), scale(layer,[indices],factor), direction(layer,seed,strength,rank),
combine(patch,patch), keep(). Indexing starts at 0. Slices exclude the end.
scale edits output columns in model.layers.L.mlp.down_proj.weight.
direction adds a seeded rank 1-4 matrix with signed relative norm strength.
Limit total change to 5% relative norm per matrix and 32 columns or rank 4.
A patch expression runs one practice trial. Read results and revise if useful.
Finish with submit(i) for a previously tested patch (1-based), submit(patch)
for a final untested patch, or keep() to keep original weights.
At most 8 code calls, 8 trials, 12 replies, 8192 generated tokens and 4M values.
Improve exact accuracy while avoiding regressions on ordinary and protected tasks."""
TASK_ONLY = """Write one patch expression. Use scale(layer,[indices],factor),
direction(layer,seed,strength,rank), combine(patch,patch) or keep().
No tensor evidence is available. Practice feedback follows each patch.
Finish with submit(i) for 1-based trial i or keep(). Limit 8 trials."""
STATIC = """Use only top, units, unitnorm, redirect, scale, direction and combine.
Return one patch for submission without practice or keep()."""


def describe(store):
    first = store.layers[0]
    shapes = {
        n.split(".", 3)[-1]: v
        for n, v in store.shapes.items()
        if n.startswith(f"model.layers.{first}.")
    }
    return f"Layers 0..{store.layers[-1]}. Typical shapes [out,in] {canonical(shapes)}"


def clean(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
        if text.startswith("python\n"):
            text = text[7:]
    return text.strip()


def submission(text):
    """Unwrap only the final submit call. The kernel still validates every expression."""
    if "submit" not in text or len(text) > 8192:
        return False, text
    try:
        tree = ast.parse(text)
        if not tree.body or sum(1 for _ in ast.walk(tree)) > 512:
            return False, text
        last = tree.body[-1]
        if not isinstance(last, ast.Expr):
            return False, text
        call = last.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "submit"
            and len(call.args) == 1
            and not call.keywords
        ):
            return False, text
        last.value = call.args[0]
        return True, ast.unparse(tree)
    except (SyntaxError, ValueError, RecursionError):
        return False, text


class Episode:
    """One clean request. No user Python, rewards or hidden examples cross the tool boundary."""

    def __init__(
        self,
        subject,
        request,
        *,
        seconds=None,
        track="tools",
        small=False,
        training=False,
        finalist=False,
        trial_cap=8,
        reload=False,
        stock=None,
    ):
        if training != (request.split == "train"):
            raise ValueError("training rewards and private tests are disjoint")
        if (
            track not in ("tools", "task", "static", "numerical", "hybrid")
            or not 1 <= trial_cap <= 8
        ):
            raise ValueError("invalid track or trial cap")
        self.subject = subject
        self.request = request
        self.track = track
        self.training = training
        self.reload = reload
        self.finalist = finalist
        self.trial_cap = trial_cap
        self.group = panels(
            request, "reward" if training else "hidden", (8, 4, 4) if small else None
        )
        self.practice = panels(request, "practice")
        self.executions = 0
        self.cases = 0
        self.stock_cache = stock if stock is not None else {}
        # Only final verification may reuse stock, never timed practice.
        self.practice_stock = None
        self.done = False
        self.trials = []
        self.transcript = []
        self.budget = Budget(seconds=seconds)
        self.store = Store(subject, self.budget)
        self.kernel = Kernel(self.store, static=track in ("static", "task"))
        self.header = request.instruction + "\n" + describe(self.store)
        self.first = None

    def _run(self, group, patch=None, force_reload=False):
        self.executions += 1
        self.cases += sum(map(len, group.values()))
        if force_reload:
            cases = [c for name in NAMES for c in group[name]]
            answers = iter(self.subject.reload_generate(cases, patch))
            return {k: [exact(c, next(answers)) for c in group[k]] for k in NAMES}
        return evaluate(self.subject, group, patch)["hits"]

    def _stock(self, group):
        key = digest(group)
        if key not in self.stock_cache:
            self.stock_cache[key] = self._run(group)
        return self.stock_cache[key]

    def observe(self):
        if self.done:
            raise RuntimeError("submission has closed the episode")
        return dict(
            text=self.header,
            track=self.track,
            history=self.transcript.copy(),
            remaining=8192 - self.budget.tokens,
            trial_cap=self.trial_cap,
        )

    def finish(self, patch=None, status=None):
        if self.done:
            raise RuntimeError("already submitted")
        try:
            meter = self.budget.submit()
        except Exceeded as exc:
            status = "timeout" if str(exc) == "timeout" else "invalid"
            meter = self.budget.record()
        # Disconnect the policy before opening a hidden/reward panel.
        self.done = True
        t = time.monotonic()
        stock = self._stock(self.group)

        def grade(p, decision):
            edited = None
            decision = decision or ("valid" if p else "keep")
            if decision == "valid":
                try:
                    edited = self._run(self.group, p, self.reload)
                except InvalidPatch:
                    decision = "invalid"
            return score(stock, edited, status=decision)

        decision = grade(patch, status)
        result = dict(
            request=self.request.id,
            task=self.request.task,
            split=self.request.split,
            patch=patch,
            decision=decision,
            meter=meter,
            history=self.transcript,
        )
        if self.first is not None and not self.training and self.first != patch:
            result["first"] = grade(self.first, None)
        else:
            result["first"] = decision
        if self.finalist and decision["accepted"]:
            from .stats import paired_sources

            extra = panels(self.request, "fresh")
            base = self._stock(extra)
            new = self._run(extra, patch, True) if patch else base
            result["preservation"] = {
                k: paired_sources([c.source for c in extra[k]], base[k], new[k])
                for k in ("ordinary", "protected")
            }
        result.update(
            executions=self.executions, cases=self.cases, evaluation_seconds=time.monotonic() - t
        )
        return dict(done=True, result=result)

    def turn(self, action, positions, generated):
        if self.done:
            raise RuntimeError("episode closed")
        try:
            self.budget.reply(positions, generated)
            text = clean(action)
            if text == "keep()":
                return self.finish([])
            final, text = submission(text)
            if final:
                if text.isdecimal():
                    idx = int(text) - 1
                    if not 0 <= idx < len(self.trials):
                        return self.finish(status="invalid")
                    return self.finish(self.trials[idx])
            try:
                if self.track == "task" and any(f in text for f in ("top", "unitnorm", "redirect")):
                    raise ValueError("no reads on task-only track")
                result = self.kernel.run(text)
                is_patch = isinstance(result, list) and all(
                    isinstance(v, dict) and "op" in v for v in result
                )
                if is_patch:
                    self.subject.validate(result)
                    if self.first is None:
                        self.first = result
                    if final or self.track == "static" or self.trial_cap == 1:
                        self.budget.trial()
                        return self.finish(result)
                    if len(self.trials) >= self.trial_cap:
                        raise Exceeded("trial cap")
                    self.budget.trial(16)
                    t = time.monotonic()
                    if self.practice_stock is None:
                        self.practice_stock = self._run(self.practice)
                    stock = self.practice_stock
                    edited = self._run(self.practice, result)
                    self.trials.append(result)
                    self.budget.practice_seconds += time.monotonic() - t
                    observation = dict(
                        trial=len(self.trials),
                        metrics=score(stock, edited, limits=(0, 0)),
                        correct=edited,
                        counts=[sum(edited[k]) for k in NAMES],
                    )
                elif final or self.track == "static":
                    return self.finish(status="invalid")
                else:
                    observation = canonical(result)[:3200]
            except (
                SyntaxError,
                TypeError,
                ValueError,
                KeyError,
                ArithmeticError,
                IndexError,
                RecursionError,
            ) as e:
                if final or self.track == "static":
                    return self.finish(status="invalid")
                observation = "error " + str(e)[:200]
            self.transcript.append([text[:1200], observation])
            self.budget.check()
            if self.budget.replies >= 12 or self.budget.tokens >= 8192:
                return self.finish(status="invalid")
            return dict(done=False, observation=self.observe())
        except Exceeded as e:
            return self.finish(status="timeout" if str(e) == "timeout" else "invalid")


class Environment:
    """Coarse RPC boundary for either a local or Colab-hosted verifier."""

    def __init__(self, subject):
        self.subject = subject
        self.stock = {}
        self.episode = None

    def call(self, method, **payload):
        if method == "start":
            if self.episode and not self.episode.done:
                raise RuntimeError("unfinished episode")
            self.episode = Episode(
                self.subject, Request(**payload.pop("request")), stock=self.stock, **payload
            )
            return self.episode.observe()
        if method == "turn":
            return self.episode.turn(**payload)
        if method == "fail":
            return self.episode.finish(status="invalid")
        if method == "control":
            from .controls import control

            result = control(self.subject, Request(**payload.pop("request")), **payload)
            for key in ("stock_hidden", "stock_practice"):
                run = result["logs"][key]
                self.stock[run["panel_hash"]] = run["hits"]
            return result
        if method == "collect":
            from .bank import collect

            reqs = [Request(**r) for r in payload.pop("requests")]
            out = Path(payload["out"])
            rows = collect(self.subject, reqs, **payload)
            return dict(rows=len(rows), out=str(out), hash=digest(rows))
        raise ValueError("unknown environment request")
