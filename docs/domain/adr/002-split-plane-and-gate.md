# ADR 002 — Distributed mode inherits the Stage 6 corrections verbatim

- Status: accepted
- Date: 2026-09-03

## Context

Stage 6 ran the distributed plane on the actual simulator and **falsified three parts of the Stage
2–4 design**, plus produced a negative result about what an LLM can be asked to compute. Promoting
the plane into a product is the moment those corrections either get carried over or quietly lost.

The four findings that constrain the implementation
([`integration_spec.md`](../../research/integration_spec.md)):

1. **§6.1 Authority order.** Ranking the autonomous escape above the inherited controller meant any
   jamming discarded the controller's command, so the escape dominated every run and the reasoning
   plane was bypassed. Dispersion was worse than the stalled baseline.
2. **§6.2 Shared referent.** Ego-local bearings made honest vehicles disagree by up to 166
   quantisation units — an order of magnitude beyond `τ_b` — purely because they occupy different
   points in space. No consistent quorum could ever form; the aggregation machinery was inert for a
   reason unrelated to faults.
3. **§6.4 Separation soundness.** `Verify` compared the vehicle's _predicted_ position against
   neighbours' _current_ positions. At simulator scale a neighbour travels 2 m per step against
   `d_min = 0.15 m`, so both vehicles passed the check and still collided: 11–23% of steps below
   `d_min`, minimum true separation 0.00 m, with the gate reporting no violation.
4. **§6.5 Split plane.** Asked to compute the swarm centroid, an `atan2` and a severity-scaled veer,
   a real model was off by a median of 35.9° and landed inside `τ_b` in only 27% of contexts. Given
   the base bearing from the flight computer and asked only for the discrete decision, the same model
   landed inside the tolerance in **100%** of contexts. Discrete-field agreement is 88–90% either way.

## Decision

Distributed mode implements the corrected design, not the original specification.

- **Admission descends `A4 → A3 → A2 → A0 → A1 → brake`** (`gate_v3`). The escape is a liveness
  fallback below the inherited controller. The original ordering stays selectable so the difference
  is measurable rather than asserted.
- **Bearing is measured from the sender's perceived swarm centroid to the destination**, plus a veer
  doctrine whose magnitude scales with locally sensed severity. Residual honest disagreement is then
  perception error plus severity disagreement, which is what `τ_b` is sized against.
- **Separation uses worst-case reachability inflation**, `dist(p_pred, q) ≥ d_min + v_max·dt`. The
  record's speed field must **not** be used for this: it is a proposal, not a state report, and a
  Byzantine neighbour understates it freely. That is INV4 applied to the envelope. Cost of the sound
  clause: 6–28% of commands braked, no measurable loss of progress.
- **Split-plane prompting.** The reasoner fills discrete fields (intent, `req_auth`, whom to
  suspect); the vehicle's own state estimator fills bearing, speed and altitude.
- **Rule G1 is reported, not enforced.** Requiring the delivered graph to be `(2F+1, F+1)`-robust
  in-round makes A3 essentially unavailable (0.00% against 1.48% at N = 5), because demand for the
  level and graph sparsity share a cause. The influence bound needs only the local counting
  condition. `enforce_g1` remains selectable.
- **Defaults:** `N = 5`, `F = 1`, `τ_b = 16` units, `κ = 1`, truncated HMAC on, `Δt` starting at 1 Hz.

Central mode keeps Ep1's blended Algorithm 2 unchanged — it is the B1 baseline, and its value is
being the thing the gate is compared _against_.

## Rejected alternatives

- **Let the LLM compute the geometry anyway.** Directly contradicted by §6.5: most proposals would be
  unaggregable, so the quorum level — the entire Byzantine contribution — would never engage.
- **Apply split-plane to central mode too.** Tempting for symmetry, but it would change the TVT
  baseline and make the A/B measure two things at once.
- **Inflate separation by the neighbour's reported speed.** Cheaper margin, still admits violations,
  and structurally unsound (INV4). A sound version needs a separate authenticated state channel.
- **Enforce G1.** Stronger on paper, removes the mechanism in practice.

## Consequences

- The gate's safety claim (INV1) holds unconditionally in `F`; only the influence bound is
  `F`-conditional. Those must be stated separately.
- Braking is a normal, visible outcome (17% of vehicle-steps at N = 5), concentrated near the
  destination. The GUI should show it as an authority level, not an error.
- A3 fires rarely. It is an exception path and the UI should not imply otherwise.
- The `req_auth` field cannot encode A4, so self-certifying operator authority is not expressible on
  the wire. Receivers still range-check every field, because nothing obliges a Byzantine sender to
  use our serializer.
