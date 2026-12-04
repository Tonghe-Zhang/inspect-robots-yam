# Omni playback modes

Use the branch's `inspect-robots-omni` entry point. It retains the Inspect
operator console, readiness gates, guardrails and grading workflow.

```bash
inspect-robots-omni run --policy omni --embodiment yam_arms \
  --instruction "pick up the orange" --config config.ini
```

The default is `--playback linear`. Alternatives:

- `--playback async`: the existing five-row, pipelined, fixed-target client.
- `--playback sync`: the original blocking request/fixed-target client.

The upstream `inspect-robots` command is unchanged. The local robot `run.sh`
uses this new entry point. Programmatic evaluations can use `run_eval` or
pass `LinearActionManager` as the public core `action_manager` argument;
the policy must have `pipelined=False` when the manager owns inference.

Linear mode vendors deploy-anything's `LinearChunkPlayback` and its bootstrap
helper from `tonghe/voice-io`, commit `43789ad`. It preserves 30 Hz model knots,
cross-chunk interpolation, one-interval extrapolation, late-arrival splicing,
and hold/recovery after a missed deadline. The initial bootstrap is the original
bounded startup ramp. No new filter or IK is added.

A spawned process performs JSON encoding, HTTP inference, and decoding. Images
are copied into reusable shared memory once per request; the process receives
only small buffer descriptors. One outstanding request owns that buffer until
completion, including across reset. The rollout samples commands at a
nominal 200 Hz (`--command-hz`). Each chunk-start observation is submitted before
that sampled command is sent; there is one outstanding request and at most one
queued successor. A reset waits for the outstanding request before resetting
server history. Every emitted command still passes through the normal core
guards and YAM.step, including the hardware joint-limit clamp.

This reuses the trajectory engine, not deploy-anything's process scheduler.
The 200 Hz rate is a requested rate, not a hard real-time guarantee: camera
publication checks and guards still run in the core rollout. Camera snapshots
and resized RGB images are cached by publication; unchanged frames are not
recopied. Frame logging is disabled in the local launch configuration. Enabling
it explicitly still invokes core's synchronous logging and can lower the rate.
Measure actual command intervals on hardware before claiming equivalent timing.
`--max-steps` is scaled to preserve its pre-existing nominal duration; explicit
`--max-seconds` remains unchanged. Homing/parking duration is unchanged.

No server image changes are required. CPU tests exercise late arrivals,
underflow hold, mode selection, request failures and reset isolation. Hardware
motion quality has not yet been verified for this adapter.

A hardware-free HTTP benchmark with three 1280x720 images measured the 5 ms
control timer p99 falling from 12.93 ms to 5.52 ms with process transport, and
maximum gap from 14.70 ms to 5.95 ms (20 requests; not a hardware guarantee).
Request latency itself was essentially unchanged: 44.52 vs 45.65 ms. This
removes GIL interference; it does not make the model faster.

## Reproducing the local evaluation settings

Copy `examples/omni-linear.ini` to a local configuration and fill in the three
camera serials for your rig. Check the CAN channel mapping before running.
The example retains the evaluation's local server URL, 1280×720 camera inputs,
three-second home ramp, J3 +20° / J4 −20° on each arm, and both grippers open.
It leaves the server's sampling and image-preprocessing defaults unchanged.

```bash
inspect-robots-omni run --config config.ini \
  --instruction "Classify two types of objects to two containers"
```

Linear playback is the default: 30 Hz action knots, nominal 200 Hz command
sampling. Use Enter at the existing readiness gates, and Esc or `/stop` to end.
The large step budget is effectively operator-ended, not truly unlimited.
These settings reproduce the client configuration, not identical stochastic
model outputs. Keep the same server image/checkpoint for comparisons.

Known limitations: `store_frames=false` prevents image files, but core still
retains images in the in-memory episode record. Long episodes can consume
substantial RAM. A long fixed-command hold was observed during hardware testing;
its cause remains unresolved. Neither issue is fixed by this configuration.
