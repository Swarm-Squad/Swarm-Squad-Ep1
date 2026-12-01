# ADR 006 - Band hold: inside the destination band, the live plane hands altitude to the flight computer

- Status: accepted
- Date: 2026-09-03

## Context

`override_gate.decode` turns a proposal's 4-bit `alt_band` into a vertical velocity toward the
**centre** of that band: `z_target = z_min + (band + 0.5) * 8 m`. In the Stage 6 harness that is the
whole altitude story and the numbers were measured with it.

Live, the destination is `(35, 150, 30)`. Band 3 spans 24-32 m with centre 28 m, so an admitted
proposal parks the swarm 2 m under the destination, and Ep1's completion check (centroid within 1 m
in 3D, or every vehicle within 2 m) never fires. Distributed mode reached the target's x-y in a third
of central mode's steps and then hovered for 24,000 more.

## Decision

Only in the live wrapper (`ObservableReasoningPlane.apply_guidance`): if the vehicle is already
inside the destination's altitude band, the vertical component of the admitted displacement is
replaced by the inherited controller's own (`base[2]`), clipped to `vz_max` and re-verified against
the envelope. If verification fails the gate's command stands.

This applies under BRAKE as well. The brake is the gate's horizontal fallback (no candidate cleared
the inflated separation margin); the vertical-only move is verified separately, and under the
`worstcase` clause a swarm near its goal is braked most of the time, so excluding BRAKE would leave
it 2 m under the destination for as long as it stays braked. Whether a `worstcase` run then squeezes
under Ep1's 1 m centroid test is down to packet-loss randomness (the 5-vehicle `low_jam` mission
did once and then twice did not); with the `static` clause it completes every time. The arrival
test in `tests/test_ep2_api.py` asserts what is guaranteed: arrival at destination altitude for
every arm, completion for central and `static`.

This is the split-plane rule (ADR 002, finding S6-5) applied to altitude: **the reasoner owns the
band, the flight computer owns the metres inside it.** Bearing and speed already came from the
flight computer; altitude was the one continuous field the record still dictated.

The research harness (`swarm_bridge`, `override_gate`) is untouched, so `tests/test_gate_properties.py`
is unchanged by construction and Stage 6 rows reproduce.

## Rejected

- **Change `decode` to fly to the destination's z.** `decode` has no destination; giving it one
  changes every harness measurement that involves altitude.
- **Loosen Ep1's completion check** (horizontal centroid plus a band tolerance). The check is not
  wrong; the plane was flying to a quantisation artefact. Loosening it would also make central mode
  complete earlier than before, muddying the comparison.
- **Exclude BRAKE from the band hold** ("brake means nothing moves"). Tried; it re-created the
  never-ending run under the sound clause. The brake candidate is `(0, 0, 0)` because no
  _horizontal_ candidate was sound; a vertical move that passes `verify` on its own is not what
  the brake was refusing.

## Consequences

- Each audit entry carries `alt_handback`; the Debrief's "Band holds" KPI and the `#gate` room's
  `band hold` badge show it.
- With the default `low_jam` scene and the `static` separation clause, distributed mode now
  completes (1541 steps against central's 2405). With the sound `worstcase` clause it arrives and
  brake-locks 1.2 m out, the Stage 6 S6-4 liveness cost, so the clause is an operator knob in the
  Reasoning section.
