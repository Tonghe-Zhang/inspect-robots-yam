"""Standard Inspect CLI with selectable Omni playback; no UI changes."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from typing import Any

import numpy as np

from inspect_robots_yam.linear_control import LinearActionManager
from inspect_robots_yam.policy import _default_post
from inspect_robots_yam.process_transport import ProcessTransport


def run_eval(
    evaluate: Any, mode: str, hz: float, task: Any, policy: Any, embodiment: Any, **kwargs: Any
) -> Any:
    """Inject playback through core's public action_manager argument."""
    if getattr(getattr(policy, "_cfg", None), "name", None) != "omni":
        return evaluate(task, policy, embodiment, **kwargs)
    policy._cfg = replace(policy._cfg, pipelined=(mode == "async"))
    if mode != "linear":
        return evaluate(task, policy, embodiment, **kwargs)
    cfg = embodiment._cfg
    if cfg.joints_are_delta or cfg.control_interface != "joints":
        raise ValueError("Linear playback requires absolute joint control")
    if cfg.settle_tolerance is not None:
        raise ValueError("Linear playback requires settling disabled")
    manager = LinearActionManager(np.column_stack((cfg.joint_low, cfg.joint_high)))
    old_post = policy._post_fn
    transport = ProcessTransport() if old_post is _default_post else None
    if transport is not None:
        policy._post_fn = transport
    old_info = embodiment.info
    old_hook = getattr(policy, "_playback_reset", None)
    policy._playback_reset = manager.close
    embodiment._cfg = replace(cfg, control_hz=hz)
    embodiment.info = replace(old_info, control_hz=hz)
    # Preserve the nominal time budget when --max-steps referred to 30 Hz rows.
    if task.max_steps is not None:
        task = replace(task, max_steps=math.ceil(task.max_steps * hz / cfg.control_hz))
    try:
        print(f"Omni playback: linear (30 Hz knots, {hz:g} Hz guarded command sampling)")
        return evaluate(task, policy, embodiment, action_manager=manager, **kwargs)
    finally:
        manager.close()
        if transport is not None:
            transport.close()
        policy._post_fn = old_post
        policy._playback_reset = old_hook
        embodiment._cfg = cfg
        embodiment.info = old_info


def main(argv: list[str] | None = None) -> int:
    """Run the unchanged operator console; default to linear chunk playback."""
    import inspect_robots
    from inspect_robots import cli

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--playback", choices=("linear", "async", "sync"), default="linear")
    parser.add_argument("--command-hz", type=float, default=200.0)
    opts, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not math.isfinite(opts.command_hz) or opts.command_hz <= 30:
        parser.error("--command-hz must be finite and greater than 30")
    original = inspect_robots.eval
    # Core CLI has no action-manager flag. Scope this adapter to this invocation;
    # all argument parsing, guards, logging, readiness and grading stay in core.
    inspect_robots.eval = lambda task, policy, embodiment, **kw: run_eval(
        original, opts.playback, opts.command_hz, task, policy, embodiment, **kw
    )
    try:
        return cli.main(rest)
    finally:
        inspect_robots.eval = original


if __name__ == "__main__":
    raise SystemExit(main())
