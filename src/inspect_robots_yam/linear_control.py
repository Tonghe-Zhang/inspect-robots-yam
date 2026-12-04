"""Deploy-anything chunk playback through Inspect's normal guarded action path.

Inference runs on one worker. Playback is sampled by the rollout thread, so
all emitted commands still pass through the framework guards and YAM.step.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
from inspect_robots.types import Action

from inspect_robots_yam._playback.linear_chunk_playback import LinearChunkPlayback


class LinearActionManager:
    """Play 30 Hz knots continuously, requesting lookahead at chunk starts."""

    def __init__(self, bounds: Any, *, clock: Any = time.monotonic) -> None:
        self.bounds = np.asarray(bounds, dtype=float)
        self.clock = clock
        self.executor: ThreadPoolExecutor | None = None
        self.pending: Future[Any] | None = None
        self.playback: Any = None
        self.identity = 0
        self.completed_identity = 0
        self.terminal: Any = None
        self.terminal_id: int | None = None
        self.token_file: str | None = None
        self.resume_file: Any = None
        self.last_command: Any = None

    def close(self) -> None:
        """Drain requests before resetting server history or starting another trial."""
        if self.executor is not None:
            # HTTP requests have the policy's bounded timeout. Do not allow an
            # old episode's reset/inference to overtake the new episode.
            self.executor.shutdown(wait=True, cancel_futures=True)
        if self.resume_file is not None:
            self.resume_file.unlink(missing_ok=True)
        self.resume_file = None
        self.last_command = None
        self.executor = None
        self.pending = None
        self.playback = None
        self.identity = 0
        self.completed_identity = 0
        self.terminal = None
        self.terminal_id = None

    def _request(self, policy: Any, observation: Any) -> None:
        if self.pending is not None or self.terminal is not None:
            return
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="linear-inference")
        # Freeze the core chunk recorder's step index, which the rollout updates.
        tap = policy
        if hasattr(policy, "_policy"):
            tap = object.__new__(type(policy))
            tap.__dict__.update(vars(policy))
        self.pending = self.executor.submit(tap.act, observation)

    def _hold_for_recovery(self, reason: str) -> None:
        import shlex
        import sys
        import uuid
        from pathlib import Path

        self.resume_file = Path(self.token_file).with_name(f"resume-{uuid.uuid4().hex}")
        command = shlex.join(
            [
                sys.executable,
                "-m",
                "inspect_robots_yam.remote_credentials",
                "--token-file",
                self.token_file,
                "--resume-file",
                str(self.resume_file),
            ]
        )
        print(
            f"\nREMOTE PAUSED: {reason}. Holding the last command; no queued actions will play."
            "\nEsc or /stop still ends the run. To renew and explicitly resume, "
            f"run in another terminal:\n{command}",
            flush=True,
        )

    def next_action(self, policy: Any, observation: Any, t: int, store: dict[str, Any]) -> Any:
        """Return a sampled command without waiting on network/model inference."""
        now = self.clock()
        if self.last_command is None:
            self.last_command = np.asarray(observation.state["joint_pos"], dtype=float).copy()
        if self.token_file:
            from pathlib import Path

            from inspect_robots_yam.remote_credentials import RemoteConnectionError, token_ready

            if self.resume_file is None and not token_ready(Path(self.token_file)):
                self._hold_for_recovery("Token missing or expiring")
            if self.resume_file is None and self.pending is not None and self.pending.done():
                error = self.pending.exception()
                if isinstance(error, RemoteConnectionError):
                    self._hold_for_recovery("Connection/authentication failure")
            if self.resume_file is not None:
                if (
                    not self.resume_file.exists()
                    or not token_ready(Path(self.token_file))
                    or (self.pending is not None and not self.pending.done())
                ):
                    return Action(data=self.last_command.copy())
                # Discard ALL old results, even a successful response arriving during pause.
                self.pending = None
                self.playback = None
                self.identity = self.completed_identity = 0
                self.terminal = self.terminal_id = None
                self.resume_file.unlink()
                self.resume_file = None
                underlying = policy
                while hasattr(underlying, "_policy"):
                    underlying = underlying._policy
                underlying._server_reset_pending = True
                print("Remote resume: starting a fresh model episode.", flush=True)
        if self.playback is None:
            self.playback = LinearChunkPlayback(1 / 30, self.bounds, self.last_command, now)
            self._request(policy, observation)
        if self.pending is not None and self.pending.done():
            chunk = self.pending.result()  # Failed requests stop the normal rollout.
            self.pending = None
            if chunk.control_hz is not None and not np.isclose(chunk.control_hz, 30):
                raise ValueError("Linear Omni playback requires 30 Hz action knots")
            self.terminal = chunk.terminal
            if not chunk.actions:
                if self.terminal is None:
                    raise ValueError("Empty action chunk")
                self.terminal_id = self.identity
            else:
                targets = np.asarray([a.data for a in chunk.actions], dtype=float)
                self.identity += 1
                self.playback.enqueue(self.identity, targets, now)
                if self.terminal is not None:
                    self.terminal_id = self.identity
            store.setdefault("_controller_inferences", []).append(
                (chunk.inference_latency_s, len(chunk.actions))
            )
        if self.terminal is not None and self.completed_identity >= self.terminal_id:
            return self.terminal
        command = self.playback.sample(now)
        while self.playback.events:
            identity, row, count, _ = self.playback.events.popleft()
            if row == count:
                self.completed_identity = max(self.completed_identity, identity)
                if identity == self.terminal_id:
                    return self.terminal
            if row == 0:
                # This observation precedes the command at the chunk boundary,
                # just as in deploy-anything's capture-before-execution path.
                self._request(policy, observation)
        self.last_command = np.asarray(command).copy()
        return Action(data=command)
