"""The primary programmer. GPU subject ownership stays outside this module."""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import tinker
from tinker_cookbook import model_info, renderers, tokenizer_utils

from .common import canonical, seedof, write
from .environment import TOOLS, TASK_ONLY, STATIC
from .forecast import DEFAULT_MODEL, forecast_probe

MINI = DEFAULT_MODEL
BASE = "thinkingmachines/Inkling-2-Mini-Base"
SMALL = "thinkingmachines/Inkling-2-Small"
# USD per million uncached prefill, generated, training tokens. Forward-only
# positions priced as uncached prefill. Actual invoices can include discounts.
RATES = {
    MINI: (0.0, 0.0, 0.0),
    BASE: (0.15, 0.50, 0.75),
    SMALL: (0.30, 1.0, 1.50),
    "thinkingmachines/Inkling-2-Mini": (0.15, 0.50, 0.75),
}


@dataclass(frozen=True)
class Config:
    model: str = MINI
    rank: int = 8
    lr: float = 1e-4
    effort: float = 0.35
    context: int = 4096
    max_tokens: int = 1024
    ttl: int = 86400
    allow_paid: bool = False

    def __post_init__(self):
        if self.model not in RATES or self.model != MINI and not self.allow_paid:
            raise ValueError("choose the free Mini ID or explicitly enable priced models")
        if not 0 < self.context <= 4096 or not 0 < self.max_tokens < self.context or self.ttl <= 0:
            raise ValueError("bad context, generation budget or TTL")


class Format:
    """Same native prompt prefix during sampling, forecasting and imitation."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.tokenizer = tokenizer_utils.get_tokenizer(cfg.model)
        self.name = model_info.get_recommended_renderer_name(cfg.model)
        self.renderer = renderers.get_renderer(self.name, self.tokenizer)
        self.options = {"effort": cfg.effort} if self.name == "tml_v0" else {}

    def prompt(self, text):
        return self.renderer.build_generation_prompt(
            [{"role": "user", "content": text}], **self.options
        ).to_ints()

    def supervised(self, text, action):
        # The renderer's mask includes the assistant's frame and end marker.
        inp, w = self.renderer.build_supervised_example(
            [{"role": "user", "content": text}, {"role": "assistant", "content": action}],
            **self.options,
        )
        ids = inp.to_ints()
        if len(ids) - 1 > self.cfg.context or len(w) != len(ids):
            raise ValueError("check action length or renderer")
        return ids, w.tolist()

    def for_forecast(self, row):
        text = TOOLS + "\n" + row["text"]
        prefix = self.prompt(text)
        ids, _ = self.supervised(text, row["action"])
        if ids[: len(prefix)] != prefix:
            raise ValueError("supervised prefix differs from sampling")
        return dict(row, prefix_ids=prefix, action_ids=ids[len(prefix) :])

    def decode(self, tokens):
        try:
            msg, termination = self.renderer.parse_response(tokens)
            if termination.value == "malformed":
                return ""
        except (ValueError, IndexError):
            return ""
        content = (msg or {}).get("content", "")
        if isinstance(content, str):
            return content
        return "".join(part.get("text", "") for part in content if part.get("type") == "text")

    def observation(self, obs):
        rules = {"task": TASK_ONLY, "static": TOOLS + "\n" + STATIC}.get(obs["track"], TOOLS)
        prompt = rules + "\n" + obs["text"]
        # Remove oldest complete turns first. Never truncate the tool contract.
        history = list(obs["history"])
        while True:
            tokens = self.prompt(
                prompt + "".join("\n> " + a + "\n" + canonical(b) for a, b in history)
            )
            if len(tokens) + min(obs["remaining"], self.cfg.max_tokens) <= self.cfg.context:
                return tokens
            if not history:
                raise ValueError("tool contract too long")
            history.pop(0)


class Backend:
    def __init__(self, cfg=Config(), out=None, *, service=None):
        self.cfg = cfg
        self.fmt = Format(cfg)
        self.service = (
            service if service is not None else tinker.ServiceClient(display_name="Eigenweight")
        )
        self.optimizer = tinker.types.AdamParams(learning_rate=cfg.lr, grad_clip_norm=1.0)
        self.ledger = []
        self.out = Path(out) if out else None
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            path = self.out / "usage.jsonl"
            if path.exists():
                self.ledger = [json.loads(s) for s in path.read_text().splitlines()]
                if any(r["model"] != cfg.model for r in self.ledger):
                    raise ValueError("model changed within a usage ledger")

    def charge(
        self, stage, *, forward=0, train=0, prefill=0, sample=0, seconds=0.0, candidate_rows=None
    ):
        f, s, t = RATES[self.cfg.model]
        cost = ((forward + prefill) * f + sample * s + train * t) / 1e6
        row = dict(
            stage=stage,
            model=self.cfg.model,
            forward=forward,
            train=train,
            prefill=prefill,
            sample=sample,
            seconds=seconds,
            estimated_token_usd=cost,
        )
        if candidate_rows is not None:
            row["candidate_rows"] = candidate_rows
        self.ledger.append(row)
        if self.out:
            with (self.out / "usage.jsonl").open("a") as out:
                out.write(canonical(row) + "\n")
        return row

    def totals(self, start=0):
        return {
            k: sum(r[k] for r in self.ledger[start:])
            for k in ("forward", "train", "prefill", "sample", "seconds", "estimated_token_usd")
        }

    def new(self, seed, checkpoint=None, resume=False):
        if checkpoint:
            fn = (
                self.service.create_training_client_from_state_with_optimizer
                if resume
                else self.service.create_training_client_from_state
            )
            return fn(checkpoint, base_model=self.cfg.model).result()
        return self.service.create_lora_training_client(
            base_model=self.cfg.model,
            rank=self.cfg.rank,
            seed=seed,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
        ).result()

    def sampler(self, path=None):
        kwargs = {"base_model": self.cfg.model}
        if path:
            info = tinker.RestClient().get_weights_info_by_tinker_path(path).result()
            if info.base_model != self.cfg.model:
                raise ValueError("checkpoint and selected Tinker tier disagree")
            kwargs["model_path"] = path
        return self.service.create_sampling_client(**kwargs).result()

    def snapshot(self, client):
        return client.save_weights_and_get_sampling_client().result()

    def save(self, client, name):
        t = time.monotonic()
        state = client.save_state(name, ttl_seconds=self.cfg.ttl).result().path
        sample = client.save_weights_for_sampler(name, ttl_seconds=self.cfg.ttl).result().path
        self.charge("save", seconds=time.monotonic() - t)
        return dict(state=state, sampler=sample, ttl_seconds=self.cfg.ttl)

    def probe(self, steps=4):
        t = time.monotonic()
        disposable = self.new(413)
        values = forecast_probe(
            disposable, self.fmt.tokenizer, self.optimizer, steps=steps, context=self.cfg.context
        )
        usage = self.charge(
            "custom_loss_probe",
            forward=values["forward_positions"],
            train=values["forward_backward_positions"],
            seconds=time.monotonic() - t,
        )
        report = dict(
            model=self.cfg.model,
            config=asdict(self.cfg),
            usage=usage,
            **values,
            passed=bool(values["improved"] and values["gradients_nonzero"]),
        )
        if self.out:
            write(self.out / "probe.json", report)
        return report

    def sample(self, sampler, prompt, limit, seed, temperature):
        t = time.monotonic()
        params = tinker.types.SamplingParams(
            max_tokens=limit,
            temperature=temperature,
            seed=seed % (2**31),
            stop=self.fmt.renderer.get_stop_sequences(),
        )
        res = sampler.sample(
            tinker.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params
        ).result()
        seq = res.sequences[0]
        self.charge(
            "sample", prefill=len(prompt), sample=len(seq.tokens), seconds=time.monotonic() - t
        )
        return dict(
            prompt=prompt,
            tokens=seq.tokens,
            logprobs=seq.logprobs,
            stop=seq.stop_reason,
            action=self.fmt.decode(seq.tokens) if seq.stop_reason == "stop" else "",
        )


def play(
    backend,
    sampler,
    env,
    request,
    *,
    training=False,
    small=False,
    seconds=None,
    seed=0,
    temperature=0.0,
    track="tools",
    trial_cap=8,
    finalist=False,
    reload=False,
):
    """Sampling is blind to the judge. Store sampled token IDs for training only."""
    start = time.monotonic()
    ledger = len(backend.ledger)
    obs = env.call(
        "start",
        request=asdict(request),
        training=training,
        small=small,
        seconds=seconds,
        track=track,
        trial_cap=trial_cap,
        finalist=finalist,
        reload=reload,
    )
    turns = []
    try:
        for step in range(12):
            prompt = backend.fmt.observation(obs)
            limit = min(backend.cfg.max_tokens, obs["remaining"], backend.cfg.context - len(prompt))
            sample = backend.sample(
                sampler, prompt, limit, seedof(request.id, seed, step), temperature
            )
            turns.append(sample)
            reply = env.call(
                "turn",
                action=sample["action"],
                positions=len(prompt),
                generated=len(sample["tokens"]),
            )
            if reply["done"]:
                break
            obs = reply["observation"]
        else:
            reply = env.call("fail")
    except BaseException:
        with contextlib.suppress(Exception):
            env.call("fail")
        raise
    result = reply["result"]
    result.update(
        total_seconds=time.monotonic() - start,
        usage=backend.totals(ledger),
        turns=turns if training else [{"action": t["action"], "stop": t["stop"]} for t in turns],
    )
    return result


def mechanism_policy(backend, sampler, seed=0):
    """Use a frozen Tinker sampler for a metered mechanism probe, without practice."""
    from .environment import describe, clean, submission
    from .interface import Kernel

    def policy(instruction, store):
        history = []
        for i in range(8):
            obs = dict(
                track="tools",
                text=instruction
                + "\n"
                + describe(store)
                + "\nNo practice here. Inspect as needed, then return one patch.",
                history=history,
                remaining=8192 - store.budget.tokens,
            )
            ids = backend.fmt.observation(obs)
            limit = min(obs["remaining"], backend.cfg.max_tokens, backend.cfg.context - len(ids))
            answer = backend.sample(sampler, ids, limit, seedof(seed, i), 0.0)
            store.budget.reply(len(ids), len(answer["tokens"]))
            _, program = submission(clean(answer["action"]))
            result = Kernel(store).run(program)
            if isinstance(result, list) and all(
                isinstance(op, dict) and "op" in op for op in result
            ):
                store.budget.trial()
                return result
            history.append([program, canonical(result)[:2400]])
        raise ValueError("no mechanism submission")

    return policy
