"""Google Colab CLI transport. The Tinker credential never goes to the GPU VM."""

from __future__ import annotations

import base64
import json
import math
import re
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from .common import canonical

# Only subject-side modules are copied, never datasets, secrets, or training state.
FILES = [
    "__init__",
    "common",
    "panels",
    "subject",
    "verifier",
    "patches",
    "scoring",
    "stats",
    "tasks",
    "bank",
    "proposals",
    "controls",
    "interface",
    "environment",
    "rendering",
    "pilot",
    "remote",
    "effects_data",
    "repair",
    "weight_signal",
    "precision",
]


def _reply(text, token):
    """A reconnect may include stale or truncated streams from other cells."""
    parts = re.findall(r"EIGEN_REPLY=([a-zA-Z0-9+/=]+)", text)
    for data in reversed(parts):
        try:
            reply = json.loads(base64.b64decode(data, validate=True))
        except ValueError:
            continue
        if not isinstance(reply, dict) or reply.get("id") != token:
            continue
        seconds = reply.get("seconds")
        if (
            type(seconds) in (int, float)
            and 0 <= seconds < math.inf
            and ("error" in reply) != ("value" in reply)
        ):
            return reply
    raise RuntimeError("missing or invalid RPC response for pending request")


class Colab:
    def __init__(self, session, timeout=900):
        if not re.fullmatch("[a-zA-Z0-9_-]+", session):
            raise ValueError("invalid session")
        self.session = session
        self.timeout = timeout
        self.transfer_seconds = 0.0

    def command(self, cmd, *args):
        result = subprocess.run(
            ["colab", cmd, "-s", self.session, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=self.timeout + 60,
        )
        if result.returncode:
            raise RuntimeError(result.stdout[-2000:])
        return result.stdout

    def _execute(self, script):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "command.py"
            path.write_text(script)
            return self.command("exec", "--timeout", str(self.timeout), "-f", str(path))

    def deploy(self, *, batch_size=64, repo=None, revision=None, sha256=None):
        from .remote import checked_subject

        spec = checked_subject(repo, revision, sha256)
        root = Path(__file__).parent
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "subject.zip"
            with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for stem in FILES:
                    z.write(root / (stem + ".py"), "wsp/" + stem + ".py")
            self.command("upload", str(bundle), "/content/eigenweight.zip")
        # Never restart an existing kernel or overwrite a resident environment.
        nonce = uuid.uuid4().hex
        script = f"""
import zipfile
import sys, subprocess, tempfile
if 'eigenweight_service' in globals():
    raise RuntimeError('An Eigenweight service is already running')
root=tempfile.mkdtemp(prefix='eigenweight-',dir='/content')
with zipfile.ZipFile('/content/eigenweight.zip') as z:
    z.extractall(root)
sys.path.insert(0,root)
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.6','accelerate>=1.0','safetensors>=0.5'])
from wsp.remote import Service
eigenweight_service=Service({int(batch_size)}, *{spec!r})
eigenweight_service.deployment_id={nonce!r}
print(eigenweight_service.info,flush=True)
"""
        try:
            return self._execute(script)
        except (RuntimeError, subprocess.TimeoutExpired, ConnectionError) as error:
            # If the WebSocket dropped during a long startup, reconnect
            # without launching another model or adopting another session.
            try:
                probe = self._execute(
                    "print(getattr(globals().get('eigenweight_service'),'deployment_id',None))"
                )
                if nonce in probe:
                    return canonical(self.call("info"))
            except (RuntimeError, subprocess.TimeoutExpired, ConnectionError):
                pass
            raise error

    def call(self, method, **payload):
        request = base64.b64encode(canonical([method, payload]).encode()).decode()
        # Text from the model is always an encoded string, never a code fragment.
        start = time.monotonic()
        token = uuid.uuid4().hex
        script = f"eigenweight_service.invoke('{request}', '{token}')"
        for attempt in range(3):
            try:
                response = _reply(self._execute(script), token)
                break
            except (
                RuntimeError,
                subprocess.TimeoutExpired,
                TimeoutError,
                ConnectionError,
                UnicodeError,
            ):
                if attempt == 2:
                    self.transfer_seconds += time.monotonic() - start
                    raise
                time.sleep(2**attempt)
        self.transfer_seconds += max(0.0, time.monotonic() - start - response["seconds"])
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["value"]

    def download(self, remote_dir, local):
        archive = self.call("archive", folder=remote_dir)
        dest = Path(local)
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temp:
            bundle = str(Path(temp) / "results.zip")
            self.command("download", archive, bundle)
            with zipfile.ZipFile(bundle) as z:
                if z.testzip():
                    raise ValueError("bad archive")
                for name in z.namelist():
                    target = (dest / name).resolve()
                    if (
                        not target.is_relative_to(dest.resolve())
                        or target.exists()
                        and target.is_file()
                    ):
                        raise FileExistsError(target)
                z.extractall(dest)
