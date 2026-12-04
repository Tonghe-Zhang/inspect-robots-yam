"""Optional robot-side adapter from joint /act requests to EEF WebSocket streaming.

Uses deploy-anything's protocol, camera pipeline, FK and virtual-leader IK.
No motors or cameras are opened here. Run it in ProcessTransport's worker so
network waits, image encoding and IK do not share the control thread's GIL.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
INPUT_KEYS = ("top_cam", "left_cam", "right_cam")
ACTION_SPACE = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
MODEL_SHAPES = ((540, 960, 3), (360, 640, 3), (360, 640, 3))


class DeployKinematics:
    """Use the same FK/IK and gripper conventions as the RL169 joint server."""

    def __init__(self) -> None:
        import deploy_anything
        from deploy_anything.components.interface.yam_eef_hardware import EefStateEncoder
        from deploy_anything.controllers import VirtualLeaderEefController

        root = Path(deploy_anything.__file__).resolve().parents[2]
        self.encoder = EefStateEncoder(str(root / "data/mujoco/yam/yam_station_visual.xml"))
        self.controller = VirtualLeaderEefController(
            model=str(root / "data/mujoco/yam/assets/i2rt_yam/yam.xml"),
            arm_joint_names=[f"joint{i}" for i in range(1, 7)] * 2,
            eef_site_names=["grasp_site", "grasp_site"],
            ik_frame_origins=((0.2525, 0.31, 0.75), (0.2525, -0.31, 0.75)),
            continuity_cost=0.3,
            acceleration_cost=0.0,
        )
        self.reset()

    def reset(self) -> None:
        """Discard all IK history at every episode boundary."""
        self.controller.reset_motion_history()
        self.tail = None
        self.previous = None

    @staticmethod
    def canonical(measured: Any) -> np.ndarray:
        """Convert open=1 client grippers to deploy-anything's closed=1 convention."""
        q = np.asarray(measured, dtype=float).copy()
        if q.shape != (14,) or not np.isfinite(q).all():
            raise ValueError("Expected finite 14D measured joints")
        q[[6, 13]] = 1 - np.clip(q[[6, 13]], 0, 1)
        return q

    def encode(self, measured: Any) -> np.ndarray:
        """Encode measured joints as the model's anchored 20D EEF observation."""
        return self.encoder.encode(self.canonical(measured))

    def plan(self, actions: Any, anchor: np.ndarray, measured: Any) -> np.ndarray:
        """Solve each row against its frozen observation, seeded from the prior target."""
        from deploy_anything.controllers.eef_pose_controller import EefPoseController

        actions = np.asarray(actions, dtype=float)
        if actions.shape != (5, 20) or not np.isfinite(actions).all():
            raise ValueError("Expected finite (5,20) EEF actions")
        seed = self.canonical(measured) if self.tail is None else self.tail.copy()
        stationary = EefPoseController.stationary_arm_mask(actions)
        held = seed.copy()
        rows = []
        for action in actions:
            target = self.controller.compute_joint_targets(
                seed, action, anchor, previous_seed_state=self.previous
            )
            target = np.asarray(target, dtype=float).copy()
            # Match the local RL169 server's sole-stationary-arm behavior.
            if bool(stationary[0]) != bool(stationary[1]):
                offset = 0 if stationary[0] else 7
                target[offset : offset + 6] = held[offset : offset + 6]
            self.previous, seed = seed, target
            rows.append(target.copy())
        self.tail = seed.copy()
        result = np.asarray(rows)
        result[:, [6, 13]] = 1 - np.clip(result[:, [6, 13]], 0, 1)
        return result


class StreamingTransport:
    """One episode-scoped WebSocket, with strict response/anchor correlation."""

    def __init__(self, *, connector: Any = None, kinematics: Any = None) -> None:
        self.connector = connector
        self.kinematics = kinematics
        self.socket = None
        self.session_id = ""
        self.sequence = 0
        self.url = ""
        self.prompt = ""
        self.hello: dict[str, Any] = {}

    def close(self) -> None:
        """Close the connection so its remote episode cannot be reused."""
        if self.socket is not None:
            self.socket.close()
            self.socket = None

    def _receive(self, deadline: float) -> dict[str, Any]:
        from deploy_anything.streaming.protocol import unpack_message

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Streaming inference timed out")
        msg = unpack_message(self.socket.recv(timeout=remaining))
        if msg["type"] != "server_hello" and msg["session_id"] != self.session_id:
            raise ValueError("Streaming session mismatch")
        if msg["type"] == "error":
            from inspect_robots_yam.remote_credentials import RemoteConnectionError

            raise RemoteConnectionError(f"Streaming server rejected request: {msg['code']}")
        return msg

    def _send(self, kind: str, **fields: Any) -> None:
        from deploy_anything.streaming.protocol import make_message, pack_message

        self.socket.send(pack_message(make_message(kind, self.session_id, **fields)))

    def _start(self, url: str, prompt: str, deadline: float) -> None:
        from deploy_anything.streaming.protocol import PROTOCOL_VERSION
        from websockets.sync.client import connect

        self.close()
        token_file = os.environ.get("OMNI_TOKEN_FILE")
        token = Path(token_file).read_text().strip() if token_file else ""
        if token and urlsplit(url).scheme != "wss":
            raise ValueError("Authenticated streaming requires wss")
        connector = self.connector or connect
        self.socket = connector(
            url,
            additional_headers={"X-Funnels-Token": token} if token else {},
            compression=None,
            max_size=64 * 1024 * 1024,
            open_timeout=max(0.01, deadline - time.monotonic()),
            close_timeout=3,
        )
        hello = self._receive(deadline)
        expected = {
            "type": "server_hello",
            "protocol_version": PROTOCOL_VERSION,
            "action_space_id": ACTION_SPACE,
            "action_dim": 20,
            "state_dim": 20,
            "action_horizon": 5,
            "replan_stride": 5,
            "action_start_offset_steps": 5,
        }
        for key, value in expected.items():
            if hello.get(key) != value:
                raise ValueError(f"Streaming contract mismatch: {key}")
        if tuple(hello["camera_keys"]) != CAMERA_KEYS:
            raise ValueError("Streaming camera order mismatch")
        shapes = hello["camera_shapes"]
        shapes = [shapes[k] for k in CAMERA_KEYS] if isinstance(shapes, dict) else shapes
        if not hello.get("max_image_tokens") and tuple(map(tuple, shapes)) != MODEL_SHAPES:
            raise ValueError("Streaming camera dimensions mismatch")
        if not hello.get("decode_options_override"):
            raise ValueError("Server must support explicit sampling settings")
        self.session_id = uuid.uuid4().hex
        self._send(
            "start_episode",
            prompt=prompt,
            robot_id="yam-robocurve",
            action_space_id=ACTION_SPACE,
            **({"camera_shapes": list(MODEL_SHAPES)} if hello.get("max_image_tokens") else {}),
        )
        if self._receive(deadline)["type"] != "episode_started":
            raise ValueError("Server did not acknowledge fresh episode")
        self.hello = hello
        self.sequence = 0
        self.url, self.prompt = url, prompt
        if self.kinematics is None:
            self.kinematics = DeployKinematics()
        self.kinematics.reset()

    def __call__(self, url: str, payload: Any, timeout: float) -> Any:
        """Return absolute joint rows; repeat frozen observations across reasoning."""
        from deploy_anything.streaming.camera_pipeline import model_inputs
        from deploy_anything.streaming.protocol import encode_jpeg_rgb

        deadline = time.monotonic() + timeout
        prompt = payload["instruction"]
        try:
            if (
                self.socket is None
                or payload.get("reset")
                or url != self.url
                or prompt != self.prompt
            ):
                self._start(url, prompt, deadline)
            frames = [np.asarray(payload[key]) for key in INPUT_KEYS]
            if any(frame.shape != (720, 1280, 3) or frame.dtype != np.uint8 for frame in frames):
                raise ValueError("Streaming adapter requires three 1280x720 uint8 RGB frames")
            # Same preprocessing as the local RL169 Docker image.
            images = model_inputs(frames, ((160, 180, 960, 540), None, None), (1, 0.5, 0.5))
            encoding = {}
            if self.hello.get("jpeg_observations"):
                images = [encode_jpeg_rgb(im, 85) for im in images]
                encoding = {"image_encoding": "jpeg", "jpeg_quality": 85}
            anchor = self.kinematics.encode(payload["state"])
            capture_time = time.monotonic_ns()
            text = []
            for _ in range(8):
                seq = self.sequence
                self.sequence += 1
                self._send(
                    "observation",
                    observation_seq=seq,
                    capture_time_ns=capture_time,
                    deadline_budget_ms=max(1, (deadline - time.monotonic()) * 1000),
                    images=images,
                    state=anchor,
                    manual=True,
                    text_temperature=0.1,
                    text_top_k=10,
                    action_temperature=0.6,
                    action_top_k=25,
                    **encoding,
                )
                route = None
                turn_id = None
                while True:
                    msg = self._receive(deadline)
                    kind = msg["type"]
                    if kind == "episode_closed":
                        if msg.get("reason") != "task_done":
                            raise RuntimeError(f"Episode closed: {msg.get('reason')}")
                        self.close()
                        return {"actions": [], "task_done": True, "text": "".join(text)}
                    if kind in ("debug", "auto_advance_state"):
                        continue
                    if kind == "observation_status":
                        if msg["observation_seq"] != seq or msg["status"] in (
                            "rejected",
                            "replaced",
                            "expired",
                        ):
                            raise ValueError("Observation was not accepted")
                        continue
                    if kind == "route":
                        if msg["observation_seq"] != seq or route is not None:
                            raise ValueError("Route observation mismatch")
                        route, turn_id = msg["route"], msg["turn_id"]
                        continue
                    if msg.get("turn_id") != turn_id or route is None:
                        raise ValueError("Reply turn mismatch")
                    if kind == "text_delta" and route == "text":
                        text.append(msg["text"])
                    elif kind == "text_done" and route == "text":
                        if msg["observation_seq"] != seq:
                            raise ValueError("Text observation mismatch")
                        break
                    elif kind == "action_chunk" and route == "action":
                        if (
                            msg["observation_seq"] != seq
                            or msg["capture_time_ns"] != capture_time
                            or msg["action_space_id"] != ACTION_SPACE
                        ):
                            raise ValueError("Action anchor mismatch")
                        rows = self.kinematics.plan(msg["actions"], anchor, payload["state"])
                        return {"actions": rows, "dt_ms": 1000 / 30, "text": "".join(text)}
                    else:
                        raise ValueError(f"Unexpected streaming event: {kind}")
            raise RuntimeError("Too many consecutive reasoning turns without an action")
        except (OSError, TimeoutError) as exc:
            from inspect_robots_yam.remote_credentials import RemoteConnectionError

            self.close()
            raise RemoteConnectionError(
                "Remote connection failed; renew credentials to resume"
            ) from exc
        except Exception as exc:
            from websockets.exceptions import WebSocketException

            from inspect_robots_yam.remote_credentials import RemoteConnectionError

            self.close()
            if isinstance(exc, WebSocketException):
                raise RemoteConnectionError(
                    "Remote WebSocket disconnected or authentication failed"
                ) from exc
            raise


_transport: StreamingTransport | None = None


def streaming_post(url: str, payload: Any, timeout: float) -> Any:
    """Dispatch within the persistent inference process; never load model weights."""
    global _transport
    if _transport is None:
        _transport = StreamingTransport()
    return _transport(url, payload, timeout)
