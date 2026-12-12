"""In-memory Colab transport. No CLI, model download, credentials or device."""

import base64
import io
import json
import re
import subprocess
from contextlib import redirect_stdout

import pytest

from wsp import colab
from wsp.common import canonical
from wsp.remote import Service


def _wire(data):
    return base64.b64encode(canonical(data).encode()).decode()


class Kernel:
    def __init__(self, failures=()):
        self.service = Service.__new__(Service)
        self.service.dispatch = self.dispatch
        self.failures = list(failures)
        self.commands = []
        self.executed = []
        self.responses = []

    def dispatch(self, method, **payload):
        self.executed.append((method, payload))
        if method == "bad":
            raise ValueError("rejected submission")
        if method == "bad_json":
            return float("nan")
        return {"trial": len(self.executed), "action": payload["action"]}

    def execute(self, script):
        match = re.fullmatch(
            r"eigenweight_service\.invoke\('([A-Za-z0-9+/=]+)', '([a-f0-9]+)'\)", script
        )
        assert match
        self.commands.append(match.groups())
        out = io.StringIO()
        with redirect_stdout(out):
            self.service.invoke(*match.groups())
        response = out.getvalue()
        self.responses.append(response)
        if self.failures:
            loss = self.failures.pop(0)
            if isinstance(loss, Exception):
                raise loss
            return loss
        return response


def _client(monkeypatch, *failures):
    transport = Kernel(failures)
    client = colab.Colab("fake")
    monkeypatch.setattr(client, "_execute", transport.execute)
    monkeypatch.setattr(colab.time, "sleep", lambda _s: None)
    return client, transport


@pytest.mark.parametrize(
    "loss",
    [
        RuntimeError("WebSocket disconnected after execution"),
        subprocess.TimeoutExpired("colab", 10),
        ConnectionResetError("lost reply"),
        "",
        "EIGEN_REPLY=b3",
        "EIGEN_REPLY=" + _wire(["unexpected response"]),
        "EIGEN_REPLY=" + _wire({"id": "stale", "seconds": 0, "value": {"trial": 99}}),
    ],
)
def test_dropped_reply_does_not_execute_twice(monkeypatch, loss):
    client, kernel = _client(monkeypatch, loss)
    result = client.call("turn", action="scale(2,[4],0.5)")
    assert result == {"trial": 1, "action": "scale(2,[4],0.5)"}
    assert len(kernel.commands) == 2 and kernel.commands[0] == kernel.commands[1]
    assert kernel.responses[0] == kernel.responses[1]
    assert kernel.executed == [("turn", {"action": "scale(2,[4],0.5)"})]
    # A genuinely new call with the same action gets its own identity.
    assert client.call("turn", action="scale(2,[4],0.5)")["trial"] == 2
    assert kernel.commands[2][1] != kernel.commands[1][1]
    assert client.transfer_seconds >= 0


def test_retry_limit_and_error_cache(monkeypatch):
    client, kernel = _client(monkeypatch, "", "", "")
    with pytest.raises(RuntimeError, match="RPC response"):
        client.call("turn", action="submit(1)")
    assert len(kernel.commands) == 3 and len(kernel.executed) == 1
    assert len(set(kernel.responses)) == 1
    for method, error in (("bad", "rejected submission"), ("bad_json", "ValueError")):
        client, kernel = _client(monkeypatch, "")
        with pytest.raises(RuntimeError, match=error):
            client.call(method, action="submit(1)")
        assert len(kernel.commands) == 2 and len(kernel.executed) == 1
        assert kernel.responses[0] == kernel.responses[1]


def test_stale_lines_and_malformed_envelope(monkeypatch):
    client, kernel = _client(monkeypatch)

    def execute(script):
        valid = kernel.execute(script)
        token = kernel.commands[-1][1]
        malformed = "EIGEN_REPLY=" + _wire({"id": token, "value": 0})
        stale = "EIGEN_REPLY=" + _wire({"id": "stale", "seconds": 0, "value": None})
        return f"{valid}\n{malformed}\n{stale}\nEIGEN_REPLY=garbage"

    monkeypatch.setattr(client, "_execute", execute)
    assert client.call("turn", action="keep()")["trial"] == 1
    assert len(kernel.commands) == 1


def test_old_or_mismatched_request_id_never_dispatches_again(monkeypatch):
    client, kernel = _client(monkeypatch)
    assert client.call("turn", action="submit(1)")["trial"] == 1
    original, token = kernel.commands[0]
    altered = _wire(["turn", {"action": "keep()"}])

    def invoke(encoded):
        out = io.StringIO()
        with redirect_stdout(out):
            kernel.service.invoke(encoded, token)
        return json.loads(base64.b64decode(out.getvalue().split("=", 1)[1]))

    assert "different payload" in invoke(altered)["error"]
    assert invoke(original)["value"]["trial"] == 1
    for _ in range(64):
        client.call("turn", action="keep()")
    assert token not in kernel.service.replies
    assert "already accepted" in invoke(original)["error"]
    assert len(kernel.executed) == 65


def test_only_archive_folder_used_for_dispatch_is_validated(monkeypatch):
    _, kernel = _client(monkeypatch)
    with pytest.raises(ValueError, match="archive folder"):
        Service.dispatch(kernel.service, "archive", folder="/other", out="/content/pilot-1")
