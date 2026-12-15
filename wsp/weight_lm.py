"""A small causal transformer over unit tokens, trained from scratch on one machine.

This is the dry run for a hosted adapter. It uses the same discrete codec and the same
next-token loss, at a size where a sweep over data and capacity costs CPU minutes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .units import LEVEL, NAMED, READ, READ_SCALE, THRESHOLD, WRITE, WRITE_SCALE, centers

KINDS = dict(read=READ, write=WRITE, read_scale=READ_SCALE, write_scale=WRITE_SCALE, bias=THRESHOLD)
LN2 = math.log(2)


@dataclass(frozen=True)
class LMConfig:
    vocab: int
    context: int
    width: int = 64
    depth: int = 2
    heads: int = 4
    outputs: int = 0  # tokens the reader can predict, counted from zero. Zero means all.

    def __post_init__(self):
        if self.width % self.heads or min(self.vocab, self.context, self.depth) < 1:
            raise ValueError("invalid transformer dimensions")
        if not 0 <= self.outputs <= self.vocab:
            raise ValueError("outputs must fit the vocabulary")


@dataclass(frozen=True)
class FitConfig:
    steps: int = 2000
    batch: int = 64
    lr: float = 2e-3
    warmup: int = 100
    weight_decay: float = 0.01
    eval_every: int = 200
    patience: int = 4  # evaluations without a new best before stopping
    seed: int = 0

    def __post_init__(self):
        if min(self.steps, self.batch, self.eval_every, self.patience) < 1 or self.lr <= 0:
            raise ValueError("invalid schedule")


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.norm1, self.norm2 = nn.LayerNorm(cfg.width), nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)
        self.up = nn.Linear(cfg.width, 4 * cfg.width)
        self.down = nn.Linear(4 * cfg.width, cfg.width)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class WeightLM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.outputs or cfg.vocab, bias=False)
        self.apply(self._init)
        for block in self.blocks:
            for layer in (block.proj, block.down):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * cfg.depth))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def size(self):
        """Parameters in the blocks. Embeddings and the readout are excluded."""
        return sum(p.numel() for p in self.blocks.parameters())

    def forward(self, tokens):
        t = tokens.shape[1]
        x = self.embed(tokens) + self.position.weight[:t]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def _loss(model, tokens, scored=None):
    logits = model(tokens[:, :-1])
    if scored is not None:  # positions the reader is not asked to predict carry no loss
        logits, tokens = logits[:, scored], tokens[:, 1:][:, scored]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens.reshape(-1))
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))


def scored(kinds, only=None):
    """Predicted positions that count toward the loss. Coordinate names are given, not guessed.

    `only` narrows the loss to some kinds of position, for instance the write coordinates
    when the read coordinates of a view are known to be unpredictable.
    """
    kinds = np.asarray(kinds)[1:]
    keep = kinds != NAMED
    if only is not None:
        keep &= np.isin(kinds, only)
    return None if keep.all() else torch.from_numpy(np.flatnonzero(keep))


@torch.no_grad()
def evaluate(model, rendered, codec, batch=512):
    """Held-out bits by kind of position, plus per-unit records for paired comparisons.

    `r2` scores the model's expected write vector against the true one. A reader with
    no information about a unit predicts the mean and scores zero.
    """
    model.eval()
    tokens = torch.from_numpy(rendered["tokens"].astype(np.int64))
    kinds = torch.from_numpy(rendered["kinds"].astype(np.int64))[1:]
    slot = torch.from_numpy(rendered["slot"].astype(np.int64))[1:]
    k = int(slot.max()) + 1
    grid = torch.tensor(centers(codec), dtype=torch.float32)
    nll = torch.zeros((len(tokens), len(kinds)))
    mean = torch.zeros((len(tokens), len(kinds)))
    for i in range(0, len(tokens), batch):
        x = tokens[i : i + batch]
        logp = F.log_softmax(model(x[:, :-1]).float(), -1)
        target = x[:, 1:, None].clamp(max=logp.shape[-1] - 1)  # names lie outside the outputs
        nll[i : i + batch] = -logp.gather(-1, target).squeeze(-1) / LN2
        levels = logp[..., LEVEL : LEVEL + codec.levels].softmax(-1)
        mean[i : i + batch] = levels @ grid
    nll[:, kinds == NAMED] = 0  # given, not predicted
    bits = {name: float(nll[:, kinds == kind].mean()) for name, kind in KINDS.items()}
    bits["all"] = float(nll[:, kinds != NAMED].mean())
    per_coord = {
        name: torch.stack([nll[:, (kinds == KINDS[name]) & (slot == u)] for u in range(k)], 1)
        for name in ("read", "write")
    }
    per_unit = {name: x.sum(-1).numpy() for name, x in per_coord.items()}
    write = kinds == WRITE
    pred = torch.stack([mean[:, write & (slot == u)] for u in range(k)], 1)
    target = torch.from_numpy(rendered["target"])
    half = (codec.levels - 1) / 2 * codec.step
    target = target.clamp(-half, half)
    err, power = ((pred - target) ** 2).sum(-1), (target**2).sum(-1)
    cosine = F.cosine_similarity(pred, target, dim=-1)
    return dict(
        bits=bits,
        r2=float(1 - err.sum() / power.sum()),
        cosine=float(cosine.mean()),
        unit_bits=per_unit,
        coord_bits={name: x.numpy().astype(np.float16) for name, x in per_coord.items()},
        position_bits=nll.mean(0).numpy(),
        unit_cosine=cosine.numpy(),
        unit_err=err.numpy(),
        unit_power=power.numpy(),
    )


def fit(model, train, val, cfg: FitConfig, log=None, probe=None, scored=None):
    """AdamW with warmup and cosine decay. Keeps the weights with the best validation loss.

    `train` and `val` are token arrays. Each epoch visits every training sequence once in
    a fresh order. Training stops early once validation stops improving. `probe` may
    return extra measurements to record beside each validation loss. `scored` limits the
    loss to the listed predicted positions.
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    data = torch.from_numpy(train.astype(np.int64))
    held = torch.from_numpy(val.astype(np.int64))
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [dict(params=decay, weight_decay=cfg.weight_decay), dict(params=plain, weight_decay=0.0)],
        lr=cfg.lr,
        betas=(0.9, 0.95),
    )
    schedule = lambda s: (
        (s + 1) / cfg.warmup
        if s < cfg.warmup
        else 0.1
        + 0.45 * (1 + math.cos(math.pi * (s - cfg.warmup) / max(1, cfg.steps - cfg.warmup)))
    )
    best, best_state, stale, history = float("inf"), None, 0, []
    order, cursor, start, running = rng.permutation(len(data)), 0, time.monotonic(), []

    @torch.no_grad()
    def validate():
        model.eval()
        total = sum(
            float(_loss(model, held[i : i + 512], scored)) * len(held[i : i + 512])
            for i in range(0, len(held), 512)
        )
        model.train()
        return total / len(held) / LN2

    model.train()
    for step in range(cfg.steps):
        if cursor + cfg.batch > len(order):
            order, cursor = rng.permutation(len(data)), 0
        index = order[cursor : cursor + cfg.batch]
        cursor += cfg.batch
        for group in opt.param_groups:
            group["lr"] = cfg.lr * schedule(step)
        loss = _loss(model, data[index], scored)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item() / LN2)
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            row = dict(
                step=step + 1,
                train=float(np.mean(running)),
                val=validate(),
                seconds=time.monotonic() - start,
            )
            running = []
            if probe:
                row.update(probe())
                model.train()
            history.append(row)
            if log:
                log(row)
            if row["val"] < best - 1e-5:
                best, stale = row["val"], 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history
