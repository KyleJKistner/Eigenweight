"""A private subject worker for the trusted evaluator.

The worker accepts JSON only. The driver should never pass the pipe, hidden
cases, or unrestricted worker access to an inspected/programming process.
"""

import contextlib
import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path

from .common import canonical
from .patches import InvalidPatch

_METHODS = frozenset(
    {
        "shapes",
        "read",
        "validate",
        "generate",
        "margins",
        "discover",
        "activity",
        "paired",
        "generate_response",
        "permutation",
        "save",
        "reload_generate",
        "materialize",
    }
)


def _worker():
    from .subject import Subject

    response = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        subject = None
        for line in sys.stdin:
            try:
                call = json.loads(line)
                name, args, kwargs = call["method"], call["args"], call["kwargs"]
                if name == "init" and subject is None:
                    subject = Subject(**kwargs)
                    result = [subject.shapes(), subject.spec]
                elif name not in _METHODS or subject is None:
                    raise ValueError("unsupported worker operation")
                else:
                    result = getattr(subject, name)(*args, **kwargs)
                encoded = canonical({"result": result})
            except Exception as exc:  # noqa: BLE001 - serialize the failure at the RPC boundary
                encoded = canonical({"error": type(exc).__name__, "message": str(exc)})
            print(encoded, file=response, flush=True)


class Verifier:
    """Own a separate subject interpreter. One client per driver, one RPC at a time.

    timeout_s bounds one service round trip, separately from the global
    per-request wall budget enforced by the interaction driver.
    """

    def __init__(
        self,
        model_path="tiny",
        device="cpu",
        batch_size=8,
        seed=0,
        dtype="auto",
        max_new_tokens=16,
        timeout_s=600,
    ):
        self.timeout_s = timeout_s
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root), TOKENIZERS_PARALLELISM="false")
        self._process = subprocess.Popen(
            [sys.executable, "-P", "-u", "-m", "wsp.verifier"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        try:
            self._shapes, self.spec = self._rpc(
                "init",
                model_path=str(model_path),
                device=str(device),
                batch_size=batch_size,
                seed=seed,
                dtype=dtype,
                max_new_tokens=max_new_tokens,
            )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        proc = self._process
        if not proc.stdin.closed:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()

    def _rpc(self, method, *args, **kwargs):
        proc = self._process
        if proc.poll() is not None:
            raise RuntimeError(f"subject worker has exited ({proc.returncode})")
        expires = time.monotonic() + self.timeout_s
        try:
            payload = canonical({"method": method, "args": args, "kwargs": kwargs})
        except (TypeError, ValueError) as exc:
            raise InvalidPatch("non-JSON values in worker request") from exc
        proc.stdin.write((payload + "\n").encode("utf-8"))
        proc.stdin.flush()
        buf = bytearray()
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            while not buf.endswith(b"\n"):
                left = expires - time.monotonic()
                if left <= 0 or not sel.select(timeout=left):
                    proc.kill()
                    self.close()
                    raise TimeoutError(f"subject operation {method} timed out")
                part = os.read(proc.stdout.fileno(), 65536)
                if not part:
                    raise RuntimeError(f"subject worker died during {method} ({proc.poll()})")
                buf.extend(part)
        reply = json.loads(buf)
        if "error" in reply:
            cls = {
                "InvalidPatch": InvalidPatch,
                "ValueError": ValueError,
                "FileExistsError": FileExistsError,
                "KeyError": KeyError,
                "FloatingPointError": FloatingPointError,
            }.get(reply["error"], RuntimeError)
            raise cls(reply["message"])
        return reply["result"]

    def shapes(self):
        return {name: tuple(shape) for name, shape in self._shapes.items()}

    def read(self, name, row_start, row_stop, col_start, col_stop):
        return self._rpc("read", name, row_start, row_stop, col_start, col_stop)

    def validate(self, patch):
        return self._rpc("validate", patch)

    def materialize(self, patch):
        return self._rpc("materialize", patch)

    def generate(self, cases, patch=None, max_new_tokens=None):
        return self._rpc("generate", cases, patch, max_new_tokens)

    def reload_generate(self, cases, patch):
        return self._rpc("reload_generate", cases=cases, patch=patch)

    def margins(self, cases, patch=None):
        return self._rpc("margins", cases, patch)

    def activity(self, cases, layers):
        return self._rpc("activity", cases, layers)

    def discover(self, cases, early, layer, k=8):
        return self._rpc("discover", cases, early, layer, k)

    def paired(self, cases, early, late, answers=True):
        return self._rpc("paired", cases, early, late, answers)

    def generate_response(self, cases, early, late, mode="c", patch=None):
        return self._rpc("generate_response", cases, early, late, mode, patch)

    def permutation(self, layer, seed):
        return self._rpc("permutation", layer, seed)

    def save(self, path, patch=None, permutations=None):
        return self._rpc("save", path, patch, permutations)


if __name__ == "__main__":
    _worker()
