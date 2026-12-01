# ADR 007 - Failure-selective recovery

- Status: accepted
- Date: 2026-10-22

## Context

A corrected controller already finishes the close re-signed lie, and the two spoofs
the range residual cannot see do not open a mission gap. Calling a 3B on every
degraded step makes the flight longer. The remaining question is whether a model
that is invoked only on a local failure, and only to choose among three intents,
changes a frozen mixed world in a way a fixed policy does not.

ADR 002 still holds. The reasoning agent owns the discrete proposal. The admission
gate owns whether it runs. The flight computer owns continuous geometry.

## Decision

Each vehicle calls the frozen `llama3.2:3b-instruct-q4_K_M` (temperature 0, one
constrained JSON prompt) only on a rising failure transition in its own bounded
history. The history is at most 100 control steps and contains no plant truth of
another vehicle, no attack label, and no hidden peer state. The transition is one
of: less than 2 m of goal progress over 50 steps, own link below `PT = 0.94` for
20 steps, or the frozen radio-range residual rejecting a signed report.

The reply is eligible one decision period (20 steps, 10 simulated seconds) later.
If it misses that deadline the episode falls back to hold. Wall-clock GPU latency
is reported beside the result and is never subtracted from simulated mission time.

A recovery ballot counts only vehicles that transitioned themselves. Peer
proposals are context. `formation_break` is admitted at A3 only with `2F+1`
mutually consistent, independently triggered records plus local stall or link
evidence. `suspect_peer` requires receiver-side residual evidence. Requested
authority above that cap is lowered. The model does not choose the bearing, the
speed, which link is released, or how long the episode lasts.

An admitted break may release only the weakest held link. The vehicle must finish
the step with at least `F+1 = 2` reliable neighbours, and the step must still
pass separation. The watchdog rejoins after 40 steps of restored links and
positive progress, and aborts at 100 steps. A new model call waits for a new
transition.

The deletion arm is a deterministic mirror with the same triggers, evidence caps,
geometry, and watchdog. On stall or link failure it always requests
`formation_break`. On a residual it always suspects that peer. The live model is
an explanation of the result only when this mirror fails the same headline bar.

Worlds 0–4 are the development gate. Worlds 5–34 stay closed until that gate
passes and the manifest, prompt, model name, scorecard, and code revision are
hashed. A failed gate is recorded. The prompt, radii, worlds, and thresholds are
not changed to reverse it.

## Rejected

- **Calling the model on a peer's alarm.** That lets one vehicle manufacture a
  quorum. The ballot counts only local transitions.
- **Letting the model name a waypoint or a speed.** ADR 002 measured that split.
  Geometry stays with the flight computer.
- **Retuning the jam radius or the prompt after a failed gate.** The mixed family
  is frozen from the published 25 m / cost 10 high jam, the 12 m obstacle, and
  the fixed 8 m re-signed insider.

## Consequences

- L3 still proposes. L2 still admits. L1 still integrates. A3 is no longer an
  unconditional bypass of every held link: a break releases at most one, and
  only inside the evidence cap.
- The manuscript may claim a distributed-model improvement only if the held-out
  card passes and the deletion arm does not. Otherwise it reports the negative.
