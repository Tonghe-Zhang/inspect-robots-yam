"""Credential expiry and latched command hold without hardware."""

import base64
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
from inspect_robots.types import Observation

from inspect_robots_yam.linear_control import LinearActionManager
from inspect_robots_yam.remote_credentials import (
    RemoteConnectionError,
    expired,
    prepare,
    token_ready,
)


def test_expired_token():
    body = base64.urlsafe_b64encode(b'{"exp":100}').decode().rstrip("=")
    assert expired("x." + body + ".x", now=101)
    assert not expired("x." + body + ".x", now=50)
    assert not expired("opaque")


def test_prompt_missing_endpoint_and_token(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "wss://example.test/")
    monkeypatch.setattr("getpass.getpass", lambda _: "opaque")
    path = tmp_path / "token"
    assert prepare(None, str(path)) == "wss://example.test/"
    assert token_ready(path)
    assert path.stat().st_mode & 0o777 == 0o600


def test_connection_failure_holds_until_explicit_resume(tmp_path):
    token = tmp_path / "token"
    token.write_text("opaque")
    m = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)))
    m.token_file = str(token)
    m.last_command = np.full(14, 0.1)
    m.pending = Future()
    m.pending.set_exception(RemoteConnectionError("lost"))
    obs = Observation(state={"joint_pos": np.zeros(14)})
    policy = SimpleNamespace(_server_reset_pending=False)
    assert np.allclose(m.next_action(policy, obs, 0, {}).data, 0.1)
    token.write_text("new-token")
    assert np.allclose(m.next_action(policy, obs, 1, {}).data, 0.1)
    assert not policy._server_reset_pending  # token change alone never resumes
    m.resume_file.write_text("resume")
    requested = []
    m._request = lambda p, o: requested.append(o)
    m.next_action(policy, obs, 2, {})
    assert policy._server_reset_pending and requested == [obs]
    assert m.pending is None and m.identity == 0
    m.close()


def test_missing_token_freezes_before_request(tmp_path):
    m = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)))
    m.token_file = str(tmp_path / "missing")
    m._request = lambda *a: (_ for _ in ()).throw(AssertionError("must not infer"))
    obs = Observation(state={"joint_pos": np.full(14, 0.2)})
    assert np.allclose(m.next_action(None, obs, 0, {}).data, 0.2)
    assert m.playback is None
    m.close()


def test_expiry_discards_inflight_response_before_resume(tmp_path):
    token = tmp_path / "token"
    m = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)))
    m.token_file = str(token)
    m.pending = Future()
    obs = Observation(state={"joint_pos": np.full(14, 0.2)})
    policy = SimpleNamespace(_server_reset_pending=False)
    m.next_action(policy, obs, 0, {})
    token.write_text("replacement")
    m.resume_file.write_text("resume")
    assert np.allclose(m.next_action(policy, obs, 1, {}).data, 0.2)
    assert not policy._server_reset_pending
    m.pending.set_result(object())  # must never parse or enqueue this stale response
    m._request = lambda *a: None
    m.next_action(policy, obs, 2, {})
    assert policy._server_reset_pending
    assert m.pending is None
    m.close()
