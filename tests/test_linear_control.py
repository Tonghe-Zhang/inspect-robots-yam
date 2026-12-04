"""Deterministic playback and selection tests; no hardware or HTTP."""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from inspect_robots.types import Action, ActionChunk, Observation

from inspect_robots_yam.linear_control import LinearActionManager
from inspect_robots_yam.omni_cli import run_eval


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_cross_chunk_and_late_arrival():
    clock = Clock()
    m = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)), clock=clock)
    obs = Observation(state={"joint_pos": np.zeros(14)})
    calls = []

    def request(policy, observation):
        calls.append(observation)
        m.pending = Future()

    m._request = request
    m.next_action(None, obs, 0, {})
    # Exact first knot avoids bootstrap displacement.
    m.pending.set_result(
        ActionChunk(actions=[Action(data=np.full(14, i * 0.01)) for i in range(5)], control_hz=30)
    )
    m.next_action(None, obs, 1, {})
    # Let bootstrap finish before evaluating chunk's own phase clock.
    clock.now = 1.0
    m.next_action(None, obs, 2, {})
    start = m.playback.segment[2]
    clock.now = start + 4.5 / 30
    before = m.next_action(None, obs, 3, {}).data
    assert np.allclose(before, 0.045)
    m.pending.set_result(
        ActionChunk(
            actions=[Action(data=np.full(14, 0.08 + i * 0.01)) for i in range(5)], control_hz=30
        )
    )
    same = m.next_action(None, obs, 4, {}).data
    assert np.allclose(before, same)  # No jump when lookahead arrives.
    clock.now = start + 4.75 / 30
    assert np.allclose(m.next_action(None, obs, 5, {}).data, 0.0625)
    clock.now = start + 5 / 30 + 1e-10
    assert np.allclose(m.next_action(None, obs, 6, {}).data, 0.08)
    assert len(calls) == 3  # one initial + one per started chunk
    m.close()
    assert m.playback is None and m.pending is None


def test_missing_chunk_holds_at_deadline():
    from inspect_robots_yam._playback.linear_chunk_playback import LinearChunkPlayback

    p = LinearChunkPlayback(1 / 30, np.tile([-10.0, 10.0], (14, 1)), np.zeros(14), 0)
    p.enqueue(1, np.array([np.full(14, i * 0.01) for i in range(5)]), 0)
    p.sample(0)
    p.sample(1)
    start = p.segment[2]
    end = p.sample(start + 5 / 30)
    assert np.allclose(end, 0.05)
    assert np.allclose(p.sample(start + 2), end)


@pytest.mark.parametrize("mode,pipelined", [("sync", False), ("async", True)])
def test_original_modes(mode, pipelined):
    from inspect_robots_yam.policy import omni_policy

    policy = omni_policy()
    seen = []
    result = run_eval(lambda *a, **kw: seen.append((a, kw)) or 7, mode, 200, None, policy, None)
    assert result == 7 and policy._cfg.pipelined == pipelined
    assert "action_manager" not in seen[0][1]


def test_linear_selection_and_cleanup():
    from dataclasses import dataclass

    from inspect_robots_yam.config import YamConfig
    from inspect_robots_yam.policy import omni_policy

    @dataclass
    class Info:
        control_hz: float = 30

    @dataclass
    class Task:
        max_steps: int = 30

    embodiment = SimpleNamespace(_cfg=YamConfig(control_hz=30), info=Info())
    policy = omni_policy()

    def evaluate(task, policy, embodiment, **kw):
        assert task.max_steps == 200
        assert embodiment._cfg.control_hz == 200
        assert not policy._cfg.pipelined
        assert isinstance(kw["action_manager"], LinearActionManager)
        policy.reset(SimpleNamespace(instruction="orange"))
        return 42

    assert run_eval(evaluate, "linear", 200, Task(), policy, embodiment) == 42
    assert embodiment._cfg.control_hz == 30
    assert policy._playback_reset is None


def test_inference_failure_is_not_silenced():
    clock = Clock()
    manager = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)), clock=clock)
    obs = Observation(state={"joint_pos": np.zeros(14)})
    manager._request = lambda *args: None
    manager.next_action(None, obs, 0, {})
    manager.pending = Future()
    manager.pending.set_exception(RuntimeError("server failed"))
    with pytest.raises(RuntimeError, match="server failed"):
        manager.next_action(None, obs, 1, {})
    manager.close()


def test_reset_waits_for_previous_inference_before_resetting_history():
    import threading

    from inspect_robots_yam.policy import omni_policy

    entered = threading.Event()
    release = threading.Event()
    reset_done = threading.Event()
    policy = omni_policy(pipelined=False, cam_height=1, cam_width=1)
    manager = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)))
    policy._playback_reset = manager.close

    def act(obs):
        entered.set()
        assert release.wait(2)
        return ActionChunk(actions=[Action(data=np.zeros(14))] * 5)

    manager._request(SimpleNamespace(act=act), None)
    assert entered.wait(2)

    def reset():
        policy.reset(SimpleNamespace(instruction="same prompt"))
        reset_done.set()

    thread = threading.Thread(target=reset)
    thread.start()
    assert not reset_done.wait(0.02)
    release.set()
    thread.join(2)
    assert reset_done.is_set() and manager.pending is None
    assert policy._server_reset_pending


def test_cli_uses_default_linear_and_restores_core(monkeypatch):
    import inspect_robots
    from inspect_robots import cli

    from inspect_robots_yam import omni_cli

    original = inspect_robots.eval
    calls = []
    monkeypatch.setattr(omni_cli, "run_eval", lambda *a, **kw: calls.append(a) or 0)

    def fake_main(argv):
        assert argv == ["run", "--policy", "omni"]
        return inspect_robots.eval(None, None, None)

    monkeypatch.setattr(cli, "main", fake_main)
    assert omni_cli.main(["run", "--policy", "omni"]) == 0
    assert calls[0][1:3] == ("linear", 200.0)
    assert inspect_robots.eval is original


def test_core_chunk_tap_preserves_submission_step():
    from inspect_robots.rollout import _ChunkTap

    chunk = ActionChunk(actions=[Action(data=np.zeros(14))] * 5, control_hz=30)
    policy = SimpleNamespace(act=lambda obs: chunk)
    records = []
    tap = _ChunkTap(policy, records)
    tap.t = 7
    manager = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)))
    manager._request(tap, None)
    tap.t = 99
    assert manager.pending.result(timeout=2) is chunk
    manager.close()
    assert records[0].t == 7


def test_done_drains_queued_chunk():
    from inspect_robots.types import DONE, Termination

    clock = Clock()
    m = LinearActionManager(np.tile([-10.0, 10.0], (14, 1)), clock=clock)
    obs = Observation(state={"joint_pos": np.zeros(14)})

    def request(policy, observation):
        if m.terminal is None:
            m.pending = Future()

    m._request = request
    m.next_action(None, obs, 0, {})
    m.pending.set_result(
        ActionChunk(actions=[Action(data=np.full(14, i * 0.01)) for i in range(5)], control_hz=30)
    )
    m.next_action(None, obs, 1, {})
    clock.now = 1.0
    m.next_action(None, obs, 2, {})
    start = m.playback.segment[2]
    terminal = Termination(DONE, "finished")
    m.pending.set_result(ActionChunk(actions=[], terminal=terminal))
    clock.now = start + 2 / 30
    assert isinstance(m.next_action(None, obs, 3, {}), Action)
    clock.now = start + 6 / 30
    assert m.next_action(None, obs, 4, {}) == terminal
    m.close()
