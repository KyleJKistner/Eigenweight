"""Frozen causal decoders, rank-eight adapters and metered-slice input.

The reader accepts already-retrieved values. It has no subject handles and does
not open any file named in an action. Row labels never enter the model input.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

TML = "thinkingmachines/TML-d24-varloop-research"
ROLES = ("gate", "up", "down", "q", "k", "v", "o", "embed", "other")
MAX_TARGETS = 640


@dataclass(frozen=True)
class ReaderConfig:
    backbone: str = "tiny"
    system: str = "hybrid"
    token_width: int = 256
    whole: bool = False
    context: int = 4096
    passes: int = 3
    device: str = "cpu"
    quantization: str = "native"
    revision: str | None = None
    gradient_checkpointing: bool = True
    d_model: int = 48  # tiny only
    max_targets: int = MAX_TARGETS

    def __post_init__(self):
        if self.system not in {"tools", "numerical", "hybrid"}:
            raise ValueError("unknown input system")
        if self.quantization not in {"native", "nf4"}:
            raise ValueError("quantization must be native or nf4")
        if self.token_width < 1 or not 1 <= self.passes <= 5 or self.context < 16:
            raise ValueError("invalid reader dimensions")
        if self.d_model % 4:
            raise ValueError("tiny width must be divisible by four")


def role_index(name):
    role = str(name).lower().split(".")
    role = role[-2] if role[-1] == "weight" and len(role) > 1 else role[-1]
    role = role.removesuffix("_proj")
    role = {"out": "down", "output": "down", "embed_tokens": "embed"}.get(role, role)
    return ROLES.index(role) if role in ROLES else len(ROLES) - 1


@dataclass
class Tokens:
    """All tensors stay on CPU until the numerical projection."""

    direction: torch.Tensor
    valid: torch.Tensor
    metadata: torch.Tensor  # log norm, zero indicator, fraction, offset, layer
    role: torch.Tensor
    link: torch.Tensor
    masked: torch.Tensor

    def __len__(self):
        return len(self.role)


def tokenize_slices(
    slices, width=256, replay="correct", whole=False, *, rng=None, mask_rate=0.0, shuffle=False
):
    """Split within a vector only. Renumber links by first occurrence per layer.

    Reassignment exchanges entire numerical payloads among equal-length slots.
    A single unmatched vector is rotated internally. Lengths and coordinates stay
    fixed. The target payload remains available for masked reconstruction.
    """
    if replay not in ("correct", "masked", "reassigned"):
        raise ValueError("unknown replay")
    ids, pieces = {}, []
    for i, item in enumerate(slices):
        x = torch.as_tensor(item["values"], dtype=torch.float32).detach().cpu()
        if x.ndim != 1 or not torch.isfinite(x).all() or x.numel() == 0:
            raise ValueError("expected nonempty, finite 1D slice")
        layer, offset = int(item["layer"]), int(item.get("offset", 0))
        if min(layer, offset) < 0:
            raise ValueError("negative coordinate")
        if whole and (len(x) != width or offset != 0):
            raise ValueError("whole mode requires complete equal-width vectors")
        ref = (layer, item["link"] if item.get("link") is not None else ("unlinked", i))
        link = ids.setdefault(ref, len(ids))
        for j in range(0, len(x), width):
            pieces.append((x[j : j + width], offset + j, layer, role_index(item["role"]), link))
    if shuffle:
        # Only reorder slots available before this action. No future evidence.
        rng.shuffle(pieces)
    n = len(pieces)
    payload = torch.zeros((n, width))
    info = torch.zeros((n, 5))
    labels = torch.zeros((n, 2), dtype=torch.long)
    lengths = torch.zeros(n, dtype=torch.long)
    by_length = defaultdict(list)
    for k, (x, off, layer, role, ref) in enumerate(pieces):
        lengths[k] = len(x)
        by_length[len(x)].append(k)
        payload[k, : len(x)] = x
        info[k, 2:] = torch.tensor((len(x) / width, math.log1p(off), math.log1p(layer)))
        labels[k] = torch.tensor((role, ref))
    if replay == "reassigned":
        for length, indexes in by_length.items():
            if len(indexes) > 1:
                payload[indexes] = payload[indexes[1:] + indexes[:1]]
            else:
                payload[indexes, :length] = payload[indexes, :length].roll(1, dims=-1)
    norm = torch.linalg.vector_norm(payload.double(), dim=-1)
    info[:, 0] = torch.where(norm > 0, norm.log(), 0)
    info[:, 1] = norm == 0
    direction = (payload.double() / norm.clamp_min(1e-300)[:, None]).float()
    valid = torch.arange(width)[None] < lengths[:, None]
    masked = [replay == "masked" or bool(mask_rate and rng.random() < mask_rate) for _ in pieces]
    return Tokens(
        direction, valid, info, labels[:, 0], labels[:, 1], torch.tensor(masked, dtype=torch.bool)
    )


class NumericalInput(nn.Module):
    def __init__(self, width, dim):
        super().__init__()
        self.payload = nn.Linear(width + 2, dim)
        self.position = nn.Linear(3, dim)
        self.role = nn.Embedding(len(ROLES), dim)
        self.missing = nn.Parameter(torch.randn(dim))
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("frequency", 10000 ** (-torch.arange(0, dim, 2).float() / dim))

    def forward(self, tokens):
        device = self.missing.device
        meta = tokens.metadata.to(device)
        coords = tokens.link.to(device)[:, None] * self.frequency
        links = torch.stack((coords.sin(), coords.cos()), -1).flatten(-2)
        slot = self.position(meta[:, 2:]) + self.role(tokens.role.to(device)) + links
        direction = tokens.direction.masked_fill(~tokens.valid, 0).to(device)
        payload = self.payload(torch.cat((direction, meta[:, :2]), -1))
        payload = torch.where(tokens.masked.to(device)[:, None], self.missing, payload)
        return self.norm(slot + payload)


class LoRA(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x.float())).to(x.dtype)


class ByteTokenizer:
    eos_token_id = 256
    bos_token_id = 257

    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, ids, **kwargs):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class TinyBlock(nn.Module):
    """Small recurrent transformer for deterministic offline integration tests."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )

    def forward(self, x):
        z = self.norm(x)
        heads = [
            layer(z).unflatten(-1, (4, -1)).transpose(1, 2)
            for layer in (self.q_proj, self.k_proj, self.v_proj)
        ]
        attn = F.scaled_dot_product_attention(*heads, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).flatten(-2))
        return x + self.ff(x)


class TinyLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(258, cfg.d_model)
        self.pos = nn.Embedding(cfg.context, cfg.d_model)
        self.block = TinyBlock(cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, 258, bias=False)

    def forward(self, x, passes):
        x = x + self.pos(torch.arange(x.size(1), device=x.device))
        for _ in range(passes):
            x = self.block(x)
        return self.norm(x)


def _load_backbone(cfg):
    if cfg.backbone == "tiny":
        if cfg.quantization != "native":
            raise ValueError("tiny does not support quantization")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(739)
            return TinyLM(cfg).to(cfg.device), ByteTokenizer(), "tiny", cfg.d_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    common = {"revision": cfg.revision, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(cfg.backbone, **common)
    tml = config.model_type == "inkling2_loop"
    if not tml and config.model_type not in {"qwen3", "llama", "qwen2"}:
        raise ValueError("unsupported backbone architecture")
    factory = AutoModelForCausalLM
    device = torch.device(cfg.device)
    kwargs = {
        "dtype": torch.float32 if device.type == "cpu" else torch.bfloat16,
        "device_map": {"": str(device)},
    }
    if tml:
        from transformers import Inkling2LoopForConditionalGeneration

        factory = Inkling2LoopForConditionalGeneration
        if cfg.quantization != "native":
            raise ValueError("use the TML checkpoint's native quantization")
    elif cfg.quantization == "nf4":
        from transformers import BitsAndBytesConfig

        if device.type != "cuda":
            raise ValueError("nf4 path requires CUDA")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    tok = AutoTokenizer.from_pretrained(cfg.backbone, **common)
    model = factory.from_pretrained(cfg.backbone, **common, **kwargs)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tok, ("tml" if tml else "hf"), config.get_text_config().hidden_size


def _text_summary(item):
    x = torch.as_tensor(item["values"]).float()
    if x.ndim != 1 or not len(x) or not x.isfinite().all():
        raise ValueError("invalid tool evidence")
    return (
        f"\n{item['layer']}.{item['role']} ref={item.get('link', '?')} "
        f"offset={item.get('offset', 0)} length={len(x)} norm={x.norm():.5g} "
        f"mean={x.mean():.5g} peak={int(x.abs().argmax())}"
    )


@dataclass
class Encoded:
    ids: list[int]
    tokens: Tokens
    start: int  # numerical token start
    action: list[int]

    def __len__(self):
        return len(self.ids) + len(self.action)


@dataclass
class Output:
    states: torch.Tensor
    direct: torch.Tensor
    margins: torch.Tensor
    coefficient: torch.Tensor
    slots: torch.Tensor


class Reader(nn.Module):
    def __init__(self, cfg: ReaderConfig):
        super().__init__()
        self.cfg = cfg
        self.lm, self.tokenizer, self.kind, dim = _load_backbone(cfg)
        self.lm.requires_grad_(False)
        self.set_passes(cfg.passes if self.kind != "hf" else 1)
        self.adapter_names = []
        for name, module in list(self.lm.named_modules()):
            # TML wraps each linear projection in its normalization/convolution.
            if not re.search(r"(?:^|\.)(q_proj|v_proj)(\.linear)?$", name):
                continue
            if self.kind == "tml" and ".language_model.layers." not in name:
                continue
            if not isinstance(module, nn.Linear):
                continue
            self.lm.set_submodule(name, LoRA(module))
            self.adapter_names.append(name)
        if not self.adapter_names:
            raise ValueError("backbone has no supported attention projections")
        if self.kind == "tml" and not self.repeated_adapters():
            raise ValueError("could not attach adapters inside the repeated block")
        self.numeric = NumericalInput(cfg.token_width, dim).to(cfg.device)
        self.heads = nn.ModuleDict(
            {
                "score": nn.Linear(dim, 1),
                "margins": nn.Linear(dim, cfg.max_targets * 5),
                "coefficient": nn.Linear(dim, 1),
                "reconstruct": nn.Linear(dim, cfg.token_width + 2),
                "next": nn.Linear(dim, cfg.token_width + 2),
                "locate": nn.Linear(dim, len(ROLES) + 2),
                "link": nn.Linear(dim, dim),
            }
        ).to(cfg.device)
        self.score_scale = (0.0, 1.0)
        self.embedding_scale = float(
            self.embedding(torch.tensor([self.tokenizer.eos_token_id], device=cfg.device))
            .float()
            .square()
            .mean()
            .sqrt()
        )
        self.eval()

    def set_passes(self, passes):
        if self.kind == "hf" and passes != 1:
            raise ValueError("fixed-depth backbones have no loop counter")
        if not 1 <= passes <= 5:
            raise ValueError("invalid passes")
        self.passes = passes
        if self.kind == "tml":
            self.lm.model.language_model.config.loop_num_passes = passes

    def repeated_adapters(self):
        if self.kind == "tiny":
            return self.adapter_names
        if self.kind == "hf":
            return []
        config = self.lm.model.language_model.config
        return [
            n
            for n in self.adapter_names
            if config.loop_layer_index_start
            <= int(n.split(".layers.")[1].split(".")[0])
            < config.loop_layer_index_end
        ]

    @property
    def embedding(self):
        return self.lm.embed if self.kind == "tiny" else self.lm.get_input_embeddings()

    def encode(
        self,
        row,
        replay="correct",
        *,
        include_action=True,
        rng=None,
        mask_rate=0.0,
        shuffle=False,
        reserve=0,
        pad_to=0,
    ):
        # Explicit allow-list. Neither endpoints nor other hidden outcomes are serialized.
        text = row["text"]
        slices = row.get("slices", [])
        if self.cfg.system == "tools":
            text += "".join(_text_summary(s) for s in slices)
            slices = []
        t = tokenize_slices(
            slices,
            self.cfg.token_width,
            replay,
            self.cfg.whole,
            rng=rng,
            mask_rate=mask_rate,
            shuffle=shuffle,
        )
        encode = lambda s: self.tokenizer.encode(s, add_special_tokens=False)
        prefix = encode(text)
        suffix = encode("\nAction:\n")
        bos = self.tokenizer.bos_token_id
        if bos is not None:
            prefix.insert(0, bos)
        if not prefix:
            prefix = encode(" ")
        action = encode(row["action"]) + [self.tokenizer.eos_token_id] if include_action else []
        size = len(prefix) + len(t) + len(suffix) + len(action)
        if size + reserve > self.cfg.context or pad_to > self.cfg.context:
            raise ValueError(f"turn requires {size + reserve} positions, limit {self.cfg.context}")
        if pad_to > size:
            prefix = [self.tokenizer.eos_token_id] * (pad_to - size) + prefix
        return Encoded(prefix + [0] * len(t) + suffix, t, len(prefix), action)

    def forward(self, item):
        ids = torch.tensor(item.ids + item.action, device=self.cfg.device)
        x = self.embedding(ids)
        start, end = item.start, item.start + len(item.tokens)
        if start < end:
            slots = self.numeric(item.tokens) * self.embedding_scale
            x = torch.cat([x[:start], slots.to(x.dtype), x[end:]])
        if self.kind == "tiny":
            states = self.lm(x[None], self.passes)[0]
        else:
            decoder = self.lm.model.language_model if self.kind == "tml" else self.lm.model
            states = decoder(inputs_embeds=x[None], use_cache=False).last_hidden_state[0]
        z = states[-1].float()
        return Output(
            states,
            self.heads["score"](z).squeeze(-1),
            self.heads["margins"](z).view(-1, 5),
            self.heads["coefficient"](states[len(item.ids) - 1].float()).squeeze(-1),
            states[start:end].float(),
        )

    def logits(self, states):
        logits = self.lm.lm_head(states).float()
        return self.lm.logit_softcap(logits) if self.kind == "tml" else logits

    def action_loss(self, item, output):
        # Project only positions preceding the target code, avoiding a full
        # 4096 x vocab logits tensor when only a short action is supervised.
        states = output.states[len(item.ids) - 1 : -1]
        target = torch.tensor(item.action, device=states.device)
        return F.cross_entropy(self.logits(states), target)

    @torch.no_grad()
    def predict(self, rows, replay="correct"):
        self.eval()
        predictions = []
        mean, scale = self.score_scale
        for row in rows:
            item = self.encode(row, replay)
            output = self(item)
            predictions.append(
                {
                    "score": float(output.direct) * scale + mean,
                    "coefficient": float(output.coefficient),
                    "positions": len(item),
                }
            )
        return predictions

    @torch.no_grad()
    def sample(self, rows, seed=0, temperature=1.0):
        """Categorical policy over audited actions under the current direct head."""
        if temperature <= 0:
            raise ValueError("sampling requires positive temperature")
        self.eval()
        scores = torch.stack([self(self.encode(row)).direct for row in rows]).cpu()
        return int(
            torch.multinomial(
                (scores / temperature).softmax(0), 1, generator=torch.Generator().manual_seed(seed)
            )
        )

    @torch.no_grad()
    def generate(self, row, max_new_tokens=128, replay="correct", temperature=0.0, seed=None):
        self.eval()
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        item = self.encode(row, replay, include_action=False)
        if len(item) >= self.cfg.context:
            raise ValueError("no room for generated action")
        for _ in range(min(max_new_tokens, self.cfg.context - len(item))):
            logits = self.logits(self(item).states[-1])
            token = (
                torch.multinomial((logits / temperature).softmax(-1).cpu(), 1, generator=generator)
                if temperature > 0
                else logits.argmax()
            )
            if int(token) == self.tokenizer.eos_token_id:
                break
            item.action.append(int(token))
        return self.tokenizer.decode(item.action, skip_special_tokens=True)
