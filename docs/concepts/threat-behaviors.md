# Threat Behaviors — Observable Acceptance Criteria

[`algorithms-and-threat-model.md`](algorithms-and-threat-model.md) says what each threat _is_.
This document says what each threat must _observably do_, so that "is the countermeasure working?"
has an answer that a test can check rather than an opinion.

Every clause below has an ID (`AC-*`) and a test that fails if the clause breaks. Tests live in
[`tests/test_threat_behaviors.py`](../../tests/test_threat_behaviors.py) (units) and
[`tests/test_threat_scenarios.py`](../../tests/test_threat_scenarios.py) (headless pipeline).

Terminology note: the codebase calls all three obstacle classes "jamming zones"
([`JammingZone`](../../src/swarm_squad_ep1/algo/base.py)) even though `physical` does not jam. That
naming is inherited and not changed here.

---

## 1. Zone geometry (all classes)

A zone has a physical radius `r_obs` and a jamming radius `r_jam = κ_J · r_obs`, with `κ_J` set by
class in `OBSTACLE_PARAMS`:

| Class      | `κ_J` | `d_base` | `d_min` | `r_jam`       |
| ---------- | ----- | -------- | ------- | ------------- |
| `physical` | 1.0   | 1.0      | 1.0     | `= r_obs`     |
| `low_jam`  | 2.0   | 0.3      | 0.1     | `2 · r_obs`   |
| `high_jam` | 2.5   | 0.1      | 0.01    | `2.5 · r_obs` |

Degradation inside the field follows the paper:
`D_final = max(d_min, d_base + (1 − d_base)(1 − d_pen))`, where
`d_pen = 1 − (d_c − r_obs)/(r_jam − r_obs)` clamped to `[0, 1]`.

- **AC-G1.** `d_pen = 0` at or beyond `r_jam`; `d_pen = 1` at or inside `r_obs`; strictly decreasing
  in between.
- **AC-G2.** `D_final = 1.0` (no degradation) anywhere outside the jamming field, for every class.
- **AC-G3.** `D_final` is monotonically non-increasing as an agent moves toward the center, and never
  below the class `d_min`.
- **AC-G4.** `high_jam` degrades strictly harder than `low_jam` at the same relative depth.

---

## 2. `physical` — hard obstacle

**Stimulus:** a `physical` zone within `r_obs + safety_margin + 10 m` of an agent.

**Required behavior**

- **AC-P1 (no comm effect).** `get_degradation_factor()` returns exactly `1.0` at every position,
  including the interior. A physical obstacle blocks; it does not jam. This is an early return in
  [`base.py`](../../src/swarm_squad_ep1/algo/base.py), not an emergent consequence of `κ_J = 1`.
- **AC-P2 (always visible).** Physical zones are known to the controller from step 0 without
  discovery. [`controller.py`](../../src/swarm_squad_ep1/algo/controller.py) builds `visible_obstacles`
  by filtering `obstacle_type == PHYSICAL`, and passes them to the path planner every step. The
  observable form of this clause is that the swarm avoids the obstacle while
  `get_discovered_obstacles()` stays **empty** — nothing was learned through comm loss.
  Note that `communication_aware` applies destination and avoidance control only _after_ the
  formation converges (the inherited converge-then-go behavior), so the effect appears over a
  transit rather than on step 1.
- **AC-P3 (repulsion points away).** `compute_response` returns a vector whose component along
  `(pos − center)` is positive whenever the agent is inside the influence range. Repulsion must
  never point into the obstacle.
- **AC-P4 (near-field escalation).** Repulsion magnitude inside `r_obs + safety_margin` is strictly
  greater than at the edge of the influence range: the handler triples strength in the danger band.
- **AC-P5 (strongest class).** At equal geometry, `physical` proactive avoidance is stronger than
  `high_jam`, which is stronger than `low_jam` (multipliers 5.0 / 4.0 / 1.5).
- **AC-P6 (planner detours).** In a headless run with a `physical` zone on the straight line to the
  destination, the swarm's closest approach to the zone center stays outside `r_obs`. The test pairs
  this against a control run with the obstacle removed, which must pass _inside_ `r_obs` — otherwise
  the obstacle was never on the path and the assertion is vacuous. Measured: closest approach
  3.96 m without the obstacle against 22.54 m with it, for `r_obs = 8 m`.

**Non-goals.** Physical obstacles do not change `d_min` (vehicle separation) and do not participate
in the V2V degradation term. A zone the swarm never approaches produces no force — zero avoidance
away from an obstacle is correct, not a failure.

---

## 3. `low_jam` and `high_jam` — communication attack

**Stimulus:** an agent enters `r_jam` of a jamming zone.

**Required behavior**

- **AC-J1 (invisible until sensed).** Jamming zones are _not_ in `visible_obstacles`. An agent learns
  about one only after its own comm quality drops — `is_inside_jamming_field` reads the agent's
  current position only and grants no prior knowledge. A test that asserts prior knowledge is
  asserting a bug.
- **AC-J2 (quality falls inside).** In a headless run, mean agent `communication_quality` inside the
  field is strictly lower than the same scenario with the zone inactive.
- **AC-J3 (safe-position tracking).** While effect `< 0.1`, the agent's current position is recorded
  as its last safe position. This is the state the `high_jam` fallback needs, so it must keep
  updating outside the field.
- **AC-J4 (inside detection).** `is_inside_jamming_field` reports `True` with effect `> 0` inside
  `r_jam`, and `False` with effect `0.0` and no zone outside it.
- **AC-J5 (`high_jam` trapped → escape).** Deep inside a `high_jam` zone (`d_c < 0.8 · r_obs`) the
  response is an emergency escape: speed strictly greater than the incoming velocity, directed
  toward the recorded safe position when one exists at least 1 m away, otherwise toward the goal at
  double speed.
- **AC-J6 (`low_jam` is passable).** `low_jam` produces a non-zero but comparatively soft avoidance
  force, and does not trigger the emergency-escape path at any depth.

**Documented non-goal — the jammed stall.** With a `high_jam` zone on the transit path (Stage 6's
C1 arm; the dashboard's default scene is a `low_jam` zone, which both reasoning modes cross), the
inherited comm-aware controller makes essentially **no net progress** (progress ≈ 0.00 against 0.98
unjammed; see [Stage 6 §4.1](../research/integration_spec.md)). The
formation term refuses to trade link quality for distance at the jamming boundary.

**This is a measured finding, not a bug in this phase.** It is the reason the distributed reasoning
plane exists. Do not "fix" it by rewriting the formation controller: Stage 6's entire comparison
depends on `algo/controller.py` being the untouched A0 baseline. No acceptance criterion here
requires a jammed swarm to reach the destination.

---

## 4. Spoofing

Spoofing runs in the MAVLink pipeline between broadcast and crypto verification
([`runner.step`](../../src/swarm_squad_ep1/research/runner.py)):

```
broadcast → sign → spoof → packet-loss → crypto filter → perceive → controller
```

Every spoofed message carries `is_spoofed = True` and `signature = None`, which is what makes the
crypto confusion matrix scoreable.

- **AC-S1 (`phantom` injects).** Adds exactly `phantom_count` messages per active zone, sender ids
  `phantom_<zone_id>_<n>`, all flagged spoofed. Phantoms are injected because the _zone_ is active,
  independent of whether any real agent is inside it — they are fake radio sources, not corrupted
  agents.
- **AC-S2 (`phantom` is stable).** Phantom positions orbit their zone center smoothly rather than
  teleporting each tick, and stay within the zone radius. Both `process` and
  `get_phantom_positions` render the same phantoms, so the 3D overlay matches the message stream.
- **AC-S3 (`position_falsification` corrupts in-zone senders only).** A position message is offset
  only when the sender's **true** position is inside the zone's physical radius. Out-of-zone senders
  pass through unmodified and unflagged.
- **AC-S4 (`position_falsification` offset is bounded and non-trivial).** The reported position
  differs from truth, with the vertical offset scaled down relative to horizontal (`mag · 0.3`).
- **AC-S5 (`coordinate` is uniform).** Every affected sender is shifted by the _same_ vector, so the
  formation stays internally consistent while being translated. This is the attack that survives
  consistency checks, and the test must assert the exact shift.
- **AC-S6 (`signature` cleared).** Any modified or injected message has `signature = None`, so an
  enabled verifier rejects it.
- **AC-S7 (perception polluted with crypto off).** In a headless run with crypto disabled, perceived
  positions diverge from ground truth while a spoofing zone is active.

---

## 5. Crypto authentication

- **AC-C1 (enabled rejects spoofs).** With crypto on, spoofed messages are rejected and scored `tp`;
  legitimately signed messages are accepted and scored `tn`. Accepted output contains no message
  with `is_spoofed = True`.
- **AC-C2 (phantom senders have no key).** A phantom sender id was never issued a key, so
  verification fails on the missing key alone. Crypto neutralizes `phantom` completely.
- **AC-C3 (disabled scores, never blocks).** With crypto off, every message is accepted; spoofed
  ones score `fn` and legitimate ones `tn`. Counters must still move so the GUI can show the
  crypto-off baseline.
- **AC-C4 (forged tag rejected as `tp`, not `fp`).** A spoofed message carrying a wrong signature is
  a true positive.
- **AC-C5 (tamper detection under every algorithm).** `hmac_sha256`, `chacha20_poly1305` and
  `aes_256_ctr` each accept a correctly signed message and reject the same message after a payload
  edit. Switching algorithms at runtime actually switches the verifier.
- **AC-C6 (metrics arithmetic).** `detection_rate`, `false_positive_rate`, `precision` and `recall`
  are computed from `tp/fp/fn/tn` with zero-denominator guards.
- **AC-C7 (headless: crypto on drops phantoms).** In a headless run with a `phantom` zone, crypto on
  yields `tp > 0` and admits no phantom into perceived state; crypto off yields `fn > 0` and phantom
  ids reach perception.

**Non-goal.** Crypto does not reduce RF jamming: an authenticated message still cannot cross a
jammed link. Jamming and spoofing countermeasures are independent, and any test coupling them is
wrong.

---

## 6. Right-hand GUI panel

The panel is the only place a user sees the above. Each control must change simulator state and each
readout must reflect it. Full audit checklist in
[`docs/concepts/gui-audit.md`](gui-audit.md).

- **AC-U1.** Formation, path-algorithm and comm-model selects reach the simulation API and are
  reflected in the Active Runtime box.
- **AC-U2.** The crypto toggle and algorithm select reach the API; Verified/Rejected and sign/verify
  timings move once traffic flows.
- **AC-U3.** The LLM Assistance toggle round-trips through `/simulation/llm_assistance`.
- **AC-U4.** Start / Stop / Reset change the running flag and agent motion.
- **AC-U5.** Adding or deleting a jamming zone (each of three classes) or a spoofing zone (each of
  three types) updates the list, the 3D overlay and agent behavior.
- **AC-U6.** Protocol stats, attack metrics, agent list and LLM Context show live values rather than
  a frozen zero state.
- **AC-U7.** Chat Control (operator MCP) still works in Ep1 and is not replaced by the Ep2 channel
  UI.
