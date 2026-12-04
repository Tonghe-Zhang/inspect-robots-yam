"""Hardware-free coverage for the optional remote streaming adapter."""

import numpy as np
import pytest

pytest.importorskip("deploy_anything")
from inspect_robots_yam.streaming_transport import ACTION_SPACE, StreamingTransport


class Kinematics:
    def encode(self, state):
        return np.zeros(20, dtype=np.float32)

    def plan(self, actions, anchor, measured):
        return np.zeros((5, 14))


class Transport(StreamingTransport):
    def __init__(self, bad_anchor=False, done=False):
        super().__init__(kinematics=Kinematics())
        self.starts = 0
        self.sent = []
        self.messages = []
        self.bad_anchor = bad_anchor
        self.done = done

    def close(self):
        self.socket = None

    def _start(self, url, prompt, deadline):
        self.starts += 1
        self.socket = object()
        self.url, self.prompt = url, prompt
        self.sequence = 0

    def _receive(self, deadline):
        return self.messages.pop(0)

    def _send(self, kind, **fields):
        self.sent.append(fields)
        seq = fields["observation_seq"]
        if self.done:
            self.messages = [{"type": "episode_closed", "reason": "task_done"}]
        elif seq == 0:
            self.messages = [
                {"type": "route", "observation_seq": seq, "route": "text", "turn_id": 0},
                {"type": "text_done", "observation_seq": seq, "turn_id": 0},
            ]
        else:
            self.messages = [
                {"type": "route", "observation_seq": seq, "route": "action", "turn_id": 1},
                {
                    "type": "action_chunk",
                    "observation_seq": seq,
                    "turn_id": 1,
                    "capture_time_ns": fields["capture_time_ns"] + self.bad_anchor,
                    "action_space_id": ACTION_SPACE,
                    "actions": np.zeros((5, 20)),
                },
            ]


def payload():
    return dict(
        instruction="test",
        state=np.zeros(14),
        reset=True,
        **{
            k: np.zeros((720, 1280, 3), dtype=np.uint8)
            for k in ("top_cam", "left_cam", "right_cam")
        },
    )


def test_reasoning_reuses_exact_observation_and_same_prompt_reset():
    t = Transport()
    for _ in range(2):
        assert t("ws://test", payload(), 10)["actions"].shape == (5, 14)
    assert t.starts == 2
    first, second = t.sent[:2]
    assert first["capture_time_ns"] == second["capture_time_ns"]
    assert first["state"] is second["state"]
    assert first["images"] is second["images"]
    assert [a.shape for a in first["images"]] == [(540, 960, 3), (360, 640, 3), (360, 640, 3)]


def test_wrong_anchor_closes_connection():
    t = Transport(bad_anchor=True)
    with pytest.raises(ValueError, match="anchor mismatch"):
        t("ws://test", payload(), 10)
    assert t.socket is None


def test_task_done_is_terminal():
    t = Transport(done=True)
    assert t("ws://test", payload(), 10)["task_done"] is True
    assert t.socket is None
