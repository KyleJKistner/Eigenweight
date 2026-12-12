"""Trusted Colab runtime. Only the controller owns this API."""

import base64
import hashlib
import json
import re
import shutil
import time
import traceback
from pathlib import Path

from .common import canonical, lock, read, write
from .environment import Environment
from .panels import QWEN_SHA
from .tasks import Request, requests
from .verifier import Verifier


def _encode(token, start, **fields):
    reply = {"id": token, "seconds": time.monotonic() - start, **fields}
    return "EIGEN_REPLY=" + base64.b64encode(canonical(reply).encode()).decode()


def checked_subject(repo, revision, sha256):
    if (repo, revision, sha256) == (None, None, None):
        return ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", QWEN_SHA)
    if not (
        re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_][a-zA-Z0-9_.-]*", repo or "")
        and re.fullmatch(r"[a-f0-9]{40}", revision or "")
        and re.fullmatch(r"[a-f0-9]{64}", sha256 or "")
    ):
        raise ValueError("pin repo, revision and sha256 together")
    return repo, revision, sha256


class Service:
    def __init__(self, batch_size, repo=None, revision=None, sha256=None):
        import torch
        from huggingface_hub import snapshot_download

        gpu = torch.cuda.get_device_name(0)
        if "A100" not in gpu:
            raise RuntimeError(f"Expected an A100, got {gpu}")
        from .rendering import fingerprint

        repo, revision, sha256 = checked_subject(repo, revision, sha256)
        path = Path(
            snapshot_download(
                repo,
                revision=revision,
                token=False,
                allow_patterns=["*.json", "model*.safetensors", "merges.txt", "tokenizer.model"],
            )
        )
        if fingerprint(path) != sha256:
            raise ValueError("subject checkpoint checksum mismatch")
        self.info = {
            "gpu": gpu,
            "torch": str(torch.__version__),
            "revision": revision,
            "repo": repo,
            "subject": sha256,
            "batch_size": batch_size,
            "max_new_tokens": 8,
            "device": "cuda",
            "dtype": "float16",
        }
        self.worker = Verifier(path, device="cuda", batch_size=batch_size, max_new_tokens=8)
        self.original = self.worker
        self.chat = False
        self.env = Environment(self.worker)

    def dispatch(self, method, **p):
        if method == "rendering":
            from .rendering import ChatSubject

            if p["chat"] != self.chat:
                if self.env.episode and not self.env.episode.done:
                    raise RuntimeError("finish episode before changing task format")
                self.chat = p["chat"]
                self.worker = ChatSubject(self.original) if self.chat else self.original
                self.env = Environment(self.worker)
            self.info["rendering"] = "chat" if self.chat else "plain"
            return self.info
        if method == "info":
            return self.info
        if method in ("repair_collect", "repair_prompts", "repair_evaluate"):
            from .repair import Repair

            config = p.pop("config")
            if not hasattr(self, "repair") or self.repair_config != (self.chat, config):
                self.repair = Repair(self.worker, **config)
                self.repair_config = (self.chat, config)
            return {
                "repair_collect": self.repair.collect,
                "repair_prompts": self.repair.prompts,
                "repair_evaluate": self.repair.evaluate,
            }[method](**p)
        if method in (
            "archive",
            "controls",
            "collect",
            "pilot_code",
            "effects",
            "weight_signal",
            "precision",
        ):
            key = "folder" if method in ("archive", "pilot_code") else "out"
            data_path = Path(p[key]).resolve()
            if data_path.parent != Path("/content") or not data_path.name.startswith(
                ("bank-", "pilot-")
            ):
                raise ValueError("expected a dedicated archive folder")
            p[key] = str(data_path)
        if method == "precision":
            from .common import digest
            from .precision import expanded_panel
            from .rendering import ChatSubject
            from .weight_signal import SIZES

            split, start, folds, dtype = (p[k] for k in ("split", "start", "folds", "dtype"))
            if (
                self.info["subject"] != QWEN_SHA
                or not self.chat
                or split not in ("train", "dev")
                or type(start) is not int
                or start % 8
                or not 0 <= start <= SIZES[split] - 8
                or type(folds) is not int
                or not 1 <= folds <= 8
                or dtype not in ("float32", "float16")
                or not data_path.name.startswith("bank-precision-")
            ):
                raise ValueError("invalid precision study shard")
            settings = dict(
                machine=self.info, split=split, start=start, folds=folds, compute_dtype=dtype
            )
            lock(data_path / "settings.json", settings)
            dst = data_path / "panels.json"
            if not dst.exists():
                if dtype == "float32" and not hasattr(self, "fp32_subject"):
                    self.fp32_subject = ChatSubject(
                        Verifier(**dict(self.original.spec, dtype="float32"))
                    )
                worker = self.fp32_subject if dtype == "float32" else self.worker
                if worker.spec["dtype"] != dtype:
                    raise ValueError("different subject dtype")
                rows = [expanded_panel(worker, split, i, folds) for i in range(start, start + 8)]
                write(dst, rows, immutable=True)
            return digest(read(dst))
        if method == "weight_signal":
            from .common import digest
            from .weight_signal import SIZES, panel

            split, start = p["split"], p["start"]
            if (
                self.info["subject"] != QWEN_SHA
                or not self.chat
                or split not in SIZES
                or type(start) is not int
                or start % 8
                or not 0 <= start <= SIZES[split] - 8
            ):
                raise ValueError("invalid weight signal shard")
            out = Path(p["out"])
            if not out.name.startswith("bank-signal-"):
                raise ValueError("expected dedicated signal folder")
            lock(out / "settings.json", dict(machine=self.info, split=split, start=start))
            dst = out / "panels.json"
            if not dst.exists():
                rows = [panel(self.worker, split, i) for i in range(start, start + 8)]
                write(dst, rows, immutable=True)
            return digest(read(dst))
        if method == "archive":
            return shutil.make_archive(p["folder"], "zip", p["folder"])
        if method == "effects":
            from .effects_data import collect_block

            return collect_block(self.worker, self.info, **p)
        if method == "pilot_code":
            from .pilot import code_control

            folder = Path(p["folder"])
            info = read(folder / "design.json")
            results = []
            if len(info["requests"]) != len(p["samples"]):
                raise ValueError("missing samples")
            for rec, sample in zip(info["requests"], p["samples"], strict=True):
                r = Request(**rec)
                control = read(folder / (r.id + ".json"))
                results.append(code_control(self.worker, r, sample, control))
            write(folder / "code.json", results)
            return {"completed": len(results)}
        if method == "controls":
            out = Path(p["out"])
            draws = requests("dev", p["seed"], p["per_task"])
            lock(out / "design.json", dict(**self.info, requests=draws, small=p["small"]))
            for r in draws:
                path = out / (r.id + ".json")
                if not path.exists():
                    result = self.env.call("control", request=vars(r), small=p["small"])
                    write(path, result, immutable=True)
                print(r.id, flush=True)
            return {"completed": len(draws)}
        return self.env.call(method, **p)

    def invoke(self, encoded, token):
        # One serial kernel. A reconnect after a dropped WebSocket must not
        # spend a second trial, submit twice or charge a second subject call.
        if not hasattr(self, "replies"):
            self.replies = {}
        if not hasattr(self, "receipts"):
            self.receipts = {}
        start = time.monotonic()
        request_hash = hashlib.sha256(encoded.encode()).digest()
        if token in self.receipts:
            if self.receipts[token] != request_hash:
                line = _encode(token, start, error="reused request ID with a different payload")
            elif token in self.replies:
                line = self.replies[token]
            else:
                line = _encode(token, start, error="request already accepted, reply unavailable")
            print(line, flush=True)
            return
        # Preserve a compact receipt for the service lifetime even when the
        # large response is evicted. Commit before dispatch, then cache before
        # printing so a failed write cannot repeat a state-changing command.
        self.receipts[token] = request_hash
        try:
            method, payload = json.loads(base64.b64decode(encoded, validate=True))
            line = _encode(token, start, value=self.dispatch(method, **payload))
        except Exception:  # noqa: BLE001 - return and cache failures across the RPC boundary
            line = _encode(token, start, error=traceback.format_exc()[-1600:])
        if len(self.replies) >= 64:
            self.replies.pop(next(iter(self.replies)))
        self.replies[token] = line
        print(line, flush=True)
