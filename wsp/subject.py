"""Frozen Qwen-style subjects, causal measurements and checkpoint export.

The subject owns all mutable tensors. Callers obtain copies only. Fetches and
scoring permissions are enforced by the experiment driver, outside this class.
"""

import re
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

_LEGAL = re.compile(r"model\.layers\.\d+\.(?:mlp\.(?:up|down|gate)|self_attn\.[qkvo])_proj\.weight")


def _tiny(seed):
    """A random, offline Qwen3 fixture, with a reversible byte tokenizer."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    vocab = {s: i for i, s in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<end>")
    cfg = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=1024,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=4096,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.eos_token_id,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Qwen3ForCausalLM(cfg), tok


def _field(case, name):
    return case[name] if isinstance(case, dict) else getattr(case, name)


class Subject:
    def __init__(
        self,
        model_path="tiny",
        device="cpu",
        batch_size=8,
        seed=0,
        dtype="auto",
        max_new_tokens=16,
    ):
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        if min(self.batch_size, self.max_new_tokens) <= 0:
            raise ValueError("batch_size and max_new_tokens must be positive")
        self.device = torch.device(device)
        if dtype == "auto":
            dtype = "float32" if self.device.type == "cpu" else "float16"
        self.spec = {
            "model_path": str(model_path),
            "device": str(device),
            "batch_size": self.batch_size,
            "seed": seed,
            "dtype": dtype,
            "max_new_tokens": self.max_new_tokens,
        }
        dt = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype]
        if str(model_path) == "tiny":
            self.model, self.tokenizer = _tiny(seed)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=False, local_files_only=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=dt,
                use_safetensors=True,
                trust_remote_code=False,
                local_files_only=True,
                attn_implementation="sdpa",
            )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval().requires_grad_(False).to(device=self.device, dtype=dt)
        self._weights = {n: v for n, v in self.model.named_parameters() if _LEGAL.fullmatch(n)}
        if not self._weights:
            raise ValueError("expected Qwen/Llama-style layer projections")
        eos = self.model.generation_config.eos_token_id
        self._stop = set(eos if isinstance(eos, list) else [eos])
        self._stop.update([self.tokenizer.eos_token_id, self.tokenizer.pad_token_id])
        self._edited = False

    def shapes(self):
        return {name: tuple(tensor.shape) for name, tensor in self._weights.items()}

    def tensor(self, name):
        return self._weights[name].detach().to(device="cpu", copy=True)

    def read(self, name, row_start, row_stop, col_start, col_stop):
        mat = self._weights[name]
        if (
            not all(type(i) is int for i in (row_start, row_stop, col_start, col_stop))
            or not 0 <= row_start < row_stop <= mat.shape[0]
            or not 0 <= col_start < col_stop <= mat.shape[1]
        ):
            raise ValueError("read out of bounds")
        return mat[row_start:row_stop, col_start:col_stop].cpu().tolist()

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _inputs(self, rows):
        if not all(rows):
            raise ValueError("empty prefix")
        width = max(map(len, rows))
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=self.device)
        mask = torch.tensor(
            [[0] * (width - len(r)) + [1] * len(r) for r in rows], device=self.device
        )
        return ids, mask

    def _forward(self, ids, mask, cache=None, use_cache=False):
        positions = (mask.cumsum(-1) - 1).clamp_min_(0)[:, -ids.size(1) :]
        return self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=use_cache,
            logits_to_keep=1,
        )

    def _greedy(self, rows, tokens, parallel=False):
        # With a clamp, both streams consume the intervened stream's output
        # tokens so the intact reference is always evaluated at the same prefix.
        ids, mask = self._inputs(rows * (2 if parallel else 1))
        cache = None
        results = [None] * len(rows)
        outputs = [[] for _ in rows]
        for _ in range(tokens):
            out = self._forward(ids, mask, cache=cache, use_cache=True)
            cache = out.past_key_values
            nxt = out.logits[-len(rows) :, -1].argmax(-1, keepdim=True)
            for i, token in enumerate(nxt.flatten().tolist()):
                if results[i] is not None:
                    continue
                done = token in self._stop
                if not done:
                    outputs[i].append(token)
                text = self.tokenizer.decode(outputs[i], clean_up_tokenization_spaces=False)
                if done or "\n" in text or "\r" in text:
                    results[i] = text.split("\n", 1)[0].split("\r", 1)[0]
            if all(ans is not None for ans in results):
                break
            ids = nxt.repeat(2, 1) if parallel else nxt
            mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
        return [
            ans
            if ans is not None
            else self.tokenizer.decode(outputs[i], clean_up_tokenization_spaces=False)
            for i, ans in enumerate(results)
        ]

    def _decode(self, cases, tokens, parallel=False):
        encoded = [self._encode(_field(c, "prompt")) for c in cases]
        # Similar lengths minimize padding. Restore input order before returning.
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        values = [None] * len(encoded)
        for start in range(0, len(order), self.batch_size):
            indices = order[start : start + self.batch_size]
            answers = self._greedy([encoded[i] for i in indices], tokens, parallel)
            for idx, answer in zip(indices, answers):
                values[idx] = answer
        return values

    @torch.inference_mode()
    def generate(self, cases, patch=None, max_new_tokens=None):
        tokens = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        with self.applied(patch) if patch is not None else nullcontext():
            return self._decode(cases, tokens)

    def _prepare(self, patch):
        from .patches import prepare

        if self._edited:
            raise RuntimeError("an edit must start from stock weights")
        return prepare(self._weights, patch)

    def validate(self, patch):
        return self._prepare(patch)[2]

    def materialize(self, patch):
        """Translate a relative procedure to literal source deltas for transfer."""
        from .patches import prepare

        if self._edited:
            raise RuntimeError("materialization requires stock weights")
        operations = []
        prepare(self._weights, patch, operations)
        return operations

    @contextmanager
    def applied(self, patch):
        originals, updates, audit = self._prepare([] if patch is None else patch)
        self._edited = True
        try:
            with torch.no_grad():
                for name, value in updates.items():
                    self._weights[name].copy_(value)
            yield audit
        finally:
            with torch.no_grad():
                for name, value in originals.items():
                    self._weights[name].copy_(value)
            self._edited = False

    def _margin_rows(self, cases):
        rows, targets, alternatives = [], [], []
        for case in cases:
            prompt, answer, other = [
                self._encode(_field(case, key)) for key in ("prompt", "answer", "alternative")
            ]
            # Hold the prompt tokenization fixed even for tokenizers that
            # would merge across a prompt/answer concatenation boundary.
            answer.append(self.tokenizer.eos_token_id)
            other.append(self.tokenizer.eos_token_id)
            pos = next((i for i, (x, y) in enumerate(zip(answer, other)) if x != y), None)
            if pos is None:
                raise ValueError("answer and alternative must differ at a token")
            rows.append(prompt + answer[:pos])
            targets.append(answer[pos])
            alternatives.append(other[pos])
        return rows, targets, alternatives

    def _margins(self, cases, parallel=False):
        result = []
        for start in range(0, len(cases), self.batch_size):
            rows, actual, alt = self._margin_rows(cases[start : start + self.batch_size])
            ids, mask = self._inputs(rows * (2 if parallel else 1))
            out = self._forward(ids, mask)
            # The last row in each left-padded example predicts the
            # first diverging answer token, without looking at its suffix.
            logits = out.logits[-len(rows) :, -1].float()
            values = logits[range(len(rows)), actual] - logits[range(len(rows)), alt]
            if not values.isfinite().all():
                raise FloatingPointError("nonfinite logit margin")
            result.extend(values.tolist())
        return result

    @torch.inference_mode()
    def margins(self, cases, patch=None):
        with self.applied(patch) if patch is not None else nullcontext():
            return self._margins(cases)

    @torch.inference_mode()
    def activity(self, cases, layers):
        """Rank MLP outputs on discovery prompts alone. Never see evaluation answers."""
        if not cases or not layers or len(set(layers)) != len(layers):
            raise ValueError("empty discovery or duplicate layers")
        records = {layer: [] for layer in layers}
        handles = []
        try:
            for layer in layers:
                target = self.model.model.layers[layer].mlp.down_proj

                def capture(module, args, layer=layer):
                    records[layer].append(args[0][:, -1].float().abs().cpu())

                handles.append(target.register_forward_pre_hook(capture))
            for i in range(0, len(cases), self.batch_size):
                batch = [self._encode(_field(c, "prompt")) for c in cases[i : i + self.batch_size]]
                self._forward(*self._inputs(batch))
        finally:
            for handle in handles:
                handle.remove()
        return [
            (
                torch.cat(records[layer]).mean(0)
                * self.model.model.layers[layer].mlp.down_proj.weight.float().norm(dim=0).cpu()
            ).tolist()
            for layer in layers
        ]

    def _deletion(self, patch):
        from .patches import InvalidPatch

        if len(patch) != 1:
            raise InvalidPatch("expected one deletion")
        op = patch[0]
        key = op.get("name", "")
        if (
            op.get("op") != "scale"
            or op.get("factor") != 0
            or not key.endswith(".mlp.down_proj.weight")
        ):
            raise InvalidPatch("expected removal of MLP output columns")
        layer = int(key.split(".")[2])
        return layer, self.model.model.layers[layer].mlp.down_proj, op["columns"]

    @torch.inference_mode()
    def discover(self, cases, early, layer, k=8):
        """Rank later units by mean absolute change × outgoing column norm."""
        self.validate(early)
        origin, _, _ = self._deletion(early)
        if not origin < layer < len(self.model.model.layers):
            raise ValueError("response must occur at a later layer")
        target = self.model.model.layers[layer].mlp.down_proj
        if not cases or type(k) is not int or not 0 < k <= target.in_features:
            raise ValueError("expected discovery cases and valid group size")
        responses = []

        def capture(_module, args):
            responses.append(args[0][:, -1].float().cpu().clone())

        handle = target.register_forward_pre_hook(capture)
        try:
            self._margins(cases)
            intact = torch.cat(responses)
            responses.clear()
            with self.applied(early):
                self._margins(cases)
            diff = (torch.cat(responses) - intact).abs().mean(0)
            impact = diff * target.weight.float().cpu().norm(dim=0)
            return impact.argsort(descending=True, stable=True)[:k].tolist()
        finally:
            handle.remove()

    @contextmanager
    def _counterfactual(self, early, late, mode):
        """Run synchronized reference/intervention streams over identical prefixes."""
        a, first, ids_a = self._deletion(early)
        b, last, ids_b = self._deletion(late)
        if not a < b:
            raise ValueError("A must precede B")
        if mode not in ("c", "rescue", "failure", "joint"):
            raise ValueError("unknown response mode")

        def drop(_module, args):
            x = args[0].clone()
            x[x.size(0) // 2 :, :, ids_a] = 0
            return (x,)

        def replace(_module, args):
            if mode == "failure":
                return None
            x = args[0].clone()
            stock, failed = x.chunk(2, dim=0)
            intact = stock[:, :, ids_b]
            # B is the input to a linear output map. In the rescue arm
            # remove B and add *only* W_B (B_after_A - B_intact).
            if mode == "joint":
                failed[:, :, ids_b] = 0
            elif mode == "c":
                failed[:, :, ids_b] = intact
            else:
                failed[:, :, ids_b] = failed[:, :, ids_b] - intact
            return (x,)

        first_handle = first.register_forward_pre_hook(drop)
        last_handle = last.register_forward_pre_hook(replace)
        try:
            yield
        finally:
            last_handle.remove()
            first_handle.remove()

    @torch.inference_mode()
    def generate_response(self, cases, early, late, mode="c", patch=None):
        """Optionally measure the causal response of an independently edited model."""
        self.validate(early + late)
        with self.applied(patch), self._counterfactual(early, late, mode):
            return self._decode(cases, self.max_new_tokens, parallel=True)

    @torch.inference_mode()
    def paired(self, cases, early, late, answers=True):
        """Endpoint measurements for singles, joint, clamp and delta-only rescue."""
        self.validate(early + late)
        values, outputs = {}, {}
        for key, patch in [("m", []), ("a", early), ("b", late), ("j", early + late)]:
            with self.applied(patch):
                values[key] = self._margins(cases)
                if answers:
                    outputs[key] = self._decode(cases, self.max_new_tokens)
        for key in ("c", "rescue"):
            with self._counterfactual(early, late, key):
                values[key] = self._margins(cases, parallel=True)
                if answers:
                    outputs[key] = self._decode(cases, self.max_new_tokens, parallel=True)
        if answers:
            values["answers"] = outputs
        return values

    def permutation(self, layer, seed):
        width = self.model.model.layers[layer].mlp.down_proj.in_features
        return torch.randperm(width, generator=torch.Generator().manual_seed(seed)).tolist()

    @contextmanager
    def permuted(self, permutations):
        """Apply new[i] = old[p[i]] jointly to gate/up rows and output columns."""
        originals = {}
        try:
            with torch.no_grad():
                for layer, indices in (permutations or {}).items():
                    if (
                        type(layer) not in (int, str)
                        or str(int(layer)) != str(layer)
                        or not 0 <= int(layer) < len(self.model.model.layers)
                    ):
                        raise ValueError("invalid layer index")
                    mlp = self.model.model.layers[int(layer)].mlp
                    if mlp.gate_proj in originals:
                        raise ValueError("duplicate permutation")
                    width = mlp.down_proj.in_features
                    if any(type(i) is not int for i in indices) or sorted(indices) != list(
                        range(width)
                    ):
                        raise ValueError("expected a bijection on units")
                    idx = torch.tensor(indices, device=self.device)
                    for matrix, axis in (
                        (mlp.gate_proj, 0),
                        (mlp.up_proj, 0),
                        (mlp.down_proj, 1),
                    ):
                        originals[matrix] = matrix.weight.detach().clone()
                        matrix.weight.copy_(matrix.weight.index_select(axis, idx))
            yield
        finally:
            with torch.no_grad():
                for matrix, weight in originals.items():
                    matrix.weight.copy_(weight)

    def save(self, path, patch=None, permutations=None):
        """Export a standalone HF checkpoint, preserving the vocabulary and model class."""
        path = Path(path)
        if path.exists() and any(path.iterdir()):
            raise FileExistsError("checkpoint destination must be empty")
        with self.applied(patch) as audit, self.permuted(permutations):
            self.model.save_pretrained(path, safe_serialization=True)
            self.tokenizer.save_pretrained(path)
        return audit

    def reload_generate(self, cases, patch):
        """Fresh model and tokenizer with no residual trial hooks or adapters."""
        with tempfile.TemporaryDirectory() as checkpoint:
            self.save(checkpoint, patch=patch)
            clean = Subject(**dict(self.spec, model_path=checkpoint))
            return clean.generate(cases)
