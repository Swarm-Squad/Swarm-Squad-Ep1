# Domain Model — Swarm Squad

Shared vocabulary for Ep1 (one supervisory LLM) and Ep2 (one reasoning agent per vehicle; its
dashboard tabs are **Surviving The Jam**, **The Digital Dialogue** and **The Debrief**). If a term
here is used loosely in code or a paper draft, this file wins.

The research that defines Ep2 lives in [`docs/research/`](../research/). Ep2 **promotes** that
design; it does not redesign it. The harness that reproduces its numbers is
`swarm_squad_ep2.research`.

## The one-line difference between Ep1 and Ep2

> In Ep1 the LLM is a **supervisor whose advice is blended**. In Ep2 it is a **proposer whose
> advice is admitted**.

Ep1 fuses LLM output into the controller with a severity-scaled weight
(`C_f = w_l·C_l + (1−w_l)·C_b`, `w_l ∈ [0.3, 0.8]`). Ep2 removes the blend: a proposal is either
admitted whole or discarded, and severity unlocks authority levels instead of scaling trust.

## Two planes (the "double multi-agent system")

| Term                      | Meaning                                                                                                                                        |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Vehicle plane `G_v`**   | Numeric. Positions, velocities, link quality, at control rate. This is Ep1's system, unchanged.                                                |
| **Reasoning plane `G_r`** | Semantic, carried as packed proposal records at `1/Δt`. A subgraph of `G_v`: reasoning traffic rides the same jammed links as control traffic. |

Raw LLM text never touches the vehicle plane, and numeric control state never touches the reasoning
plane except as a digest. Reasoning agents talk only to reasoning agents; controllers talk only to
controllers. The single downward path is the gate.

## Vehicle-local layer stack

| Layer                     | Role                                                                           | Deterministic |
| ------------------------- | ------------------------------------------------------------------------------ | ------------- |
| **L4 Operator**           | Human via the MCP-style command interface; audit log                           | yes           |
| **L3 Reasoning agent**    | Per-vehicle LLM. Consumes local digest + neighbour records, emits one proposal | **no**        |
| **L2 Admission gate**     | Schema, envelope, evidence, arbitration. Emits `(a*, u)`                       | yes           |
| **L1 Deterministic core** | `u = G_i + M_i`, tangent escape, local replanning                              | yes           |
| **L0 Plant / channel**    | `q̇ = u`; link quality and jamming feeding `s_i`, `J_n`                         | —             |

L1 never waits on L2, L3 or the network. Nothing above L2 can write L1 state.

## Authority lattice

Trust order `A0 < A1 < A2 < A3 < A4`:

| Level                  | Source                                                              | Evidence required                            |
| ---------------------- | ------------------------------------------------------------------- | -------------------------------------------- |
| **A4** Operator        | Human                                                               | Operator identity, autonomy level permits it |
| **A3** Quorum override | ≥ `2F+1` mutually consistent peer records from **distinct** sources | Quorum certificate                           |
| **A2** Local override  | The vehicle's own reasoning agent                                   | Valid schema, inside envelope, fresh         |
| **A1** Reactive escape | L1, deterministic                                                   | Jamming sensed (`s_i > 0`)                   |
| **A0** Nominal         | L1, deterministic                                                   | none                                         |

**Admission order is not the reverse of the trust order.** It descends
`A4 → A3 → A2 → A0 → A1 → brake` (`gate_v3`). The escape is a _liveness fallback_, not an authority:
because the escape candidate exists whenever severity is non-zero, ranking it above the inherited
controller made any jamming discard the controller's command and bypass the reasoning plane
entirely. Measured in Stage 6 §6.1.

## Invariants

- **INV1 Envelope containment** — every executed command is inside the safety envelope, at every
  level including A4. Unconditional in `F`.
- **INV2 Gate determinism** — the gate is a pure function of its inputs; all stochasticity is above
  it in L3.
- **INV3 Monotone evidence** — a higher-impact action never requires weaker evidence.
- **INV4 No self-certification** — no sender-supplied field is an authority multiplier. Extends to
  the **safety envelope**: no sender-supplied quantity may enter a separation or connectivity margin.
- **INV5 Liveness floor** — `A0` is always admissible; brake is feasible from any feasible state.

Safety (INV1) is unconditional. Bounded Byzantine influence is conditional on `F` being a true upper
bound on the number of faults.

## Message vocabulary

| Term                 | Meaning                                                                                                                                                                                                                                                                                                  |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Proposal**         | A request, never a command: "I propose action `intent` with parameters `p`, on evidence `e`, requesting authority `req_auth`." Nothing on the wire addresses another vehicle's actuators.                                                                                                                |
| **R1 / R2 / R3**     | Three representations of one record: constrained JSON inside a vehicle (R1), the packed record on the air (R2, canonical), a rendered English sentence for operator and audit (R3).                                                                                                                      |
| **Intent**           | The discrete action class (`egress_bearing`, `formation_break`, `suspect_peer`, …).                                                                                                                                                                                                                      |
| **`req_auth`**       | Requested authority, 2 bits, `0 = A0 … 3 = A3`. **A4 is not representable**, so a peer cannot claim operator authority — the attack does not exist on the wire.                                                                                                                                          |
| **Shared referent**  | A proposal field must denote a quantity every honest sender estimates _of the same thing_. Bearing is measured from the sender's perceived swarm **centroid** to the destination, not from its own position — ego-local bearings make honest vehicles disagree by geometry alone and no quorum can form. |
| **Equivocation**     | Two differing payloads for one `(src, seq)`. The one Byzantine behaviour a receiver can prove locally; the source is dropped.                                                                                                                                                                            |
| **Canonicalisation** | Exactly one record per source per round, freshest wins. Proposition 4 counts _distinct sources_, so without this a single fault takes two quorum slots.                                                                                                                                                  |

## Aggregation vocabulary

| Term                   | Meaning                                                                                                                                                                                                                                                           |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`F`**                | Tolerated number of Byzantine reasoning agents in a neighbourhood.                                                                                                                                                                                                |
| **Counting condition** | `≥ 2F+1` pairwise-consistent records from distinct sources. Locally checkable from the inbox. This is what the influence bound actually needs.                                                                                                                    |
| **`τ_b`**              | Consistency tolerance on bearing, 16 units (11.25°). A security parameter: worst-case adversarial influence equals it, and it sits below the per-round turn limit.                                                                                                |
| **`κ`**                | Ratio of max to min receiver-computed weight. `κ = 1` (unweighted) on the intent path — weighting shrank quorum availability and left worst-case influence unchanged.                                                                                             |
| **W-MSR**              | Trim-and-average, used on the **scalar** path (severity, link-quality maps) where a mean is meaningful. Never on the intent path: the trim reference is computed over the contaminated set, so one Byzantine record changes _which honest record_ gets discarded. |
| **Rule G1**            | Runtime `(r, s)`-robustness check on the observed reasoning graph. **Reported, not enforced** — demand for quorum and graph sparsity share a cause (jamming), so enforcing it made the quorum level essentially unavailable.                                      |

## Reasoners

| Term                 | Meaning                                                                                                                                                                                                                                                                                                                                                         |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`HonestReasoner`** | Deterministic stand-in implementing the doctrine. Used for long sweeps, and as the per-vehicle fallback when a live model times out.                                                                                                                                                                                                                            |
| **`LLMReasoner`**    | Calls a real model per vehicle per round.                                                                                                                                                                                                                                                                                                                       |
| **Split-plane rule** | Within a vehicle, the reasoning agent owns **discrete** fields (intent, authority request, whom to suspect); the flight computer owns **continuous** ones (bearing, speed, altitude). A model asked to compute the geometry itself was off by a median of 35.9° and only 27% of its proposals were aggregable; given the base bearing it reproduced it exactly. |
| **Central mode**     | Ep1's single `LLMAssistanceController` with the blended weight.                                                                                                                                                                                                                                                                                                 |
| **Distributed mode** | N per-vehicle reasoners behind the gate. No blending.                                                                                                                                                                                                                                                                                                           |

## The Ep2 dashboard

The whole simulator is **Swarm Squad**. Episode II's three tabs carry their own titles:

| Tab        | Title                    | Holds                                                             |
| ---------- | ------------------------ | ----------------------------------------------------------------- |
| Simulation | **Surviving The Jam**    | The 3D scene and the knobs that decide the next run.              |
| Dialogue   | **The Digital Dialogue** | The channels and rooms.                                           |
| Debrief    | **The Debrief**          | Every read-only readout: KPIs, charts, tables. _Avoid_: Analysis. |

| Term                   | Meaning                                                                                                                                                                                                                                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Participant**        | Something that can be listened to: the Swarm, one Vehicle, or one LLM (reasoning agent). LLM participants exist only in distributed mode.                                                                                                                                                                                       |
| **Channel**            | One participant's set of rooms. Selecting a participant selects its channel. _Avoid_: category, server, group.                                                                                                                                                                                                                  |
| **Room**               | One message stream inside a channel. Names start with `#`.                                                                                                                                                                                                                                                                      |
| **`#operator`**        | The MCP command chat, in the Swarm channel. The **only writable room**: a human typing into a machine room would fabricate a proposal from a source that never sent one.                                                                                                                                                        |
| **`#supervisor`**      | Ep1's central LLM guidance. Swarm channel, central mode only.                                                                                                                                                                                                                                                                   |
| **`#reasoning-plane`** | Peer records as delivered over the air (I2), rendered from the codebook. No prose was ever on the wire. Swarm channel, distributed only.                                                                                                                                                                                        |
| **`#gate-audit`**      | One line per admission decision (I5): level granted, quorum size, admitted `u`. Swarm channel, distributed only.                                                                                                                                                                                                                |
| **`#telemetry`**       | A vehicle's position, speed, link quality, jammed flag (I1). Keyed on state, so a parked vehicle says so once.                                                                                                                                                                                                                  |
| **`#neighbours`**      | A vehicle's link to each other vehicle as the formation term sees it: quality, LOS/NLOS, distance, reliable or not. One line per change.                                                                                                                                                                                        |
| **`#my-llm`**          | A vehicle and its own reasoning agent: digest in, gate decision and admitted command out (I1, I4, I5).                                                                                                                                                                                                                          |
| **`#proposals`**       | A reasoning agent's own record each round (I3) and whether it came from the live model or the doctrine.                                                                                                                                                                                                                         |
| **`#peers`**           | The records a reasoning agent actually received this round, by sender, and which peers went silent.                                                                                                                                                                                                                             |
| **`#gate`**            | What the admission gate did with one reasoning agent's proposals (I5).                                                                                                                                                                                                                                                          |
| **Neighbour**          | Measured, never assumed. For a vehicle: another vehicle, ranked by link quality. For a reasoning agent: a peer whose record landed in its inbox this round.                                                                                                                                                                     |
| **Presence**           | The dot beside a member: reliable (link at or above `PT`), degraded, jammed or silent; and for a reasoning agent, live model, doctrine, or Byzantine.                                                                                                                                                                           |
| **Alert**              | A transition the operator should notice: a vehicle becomes jammed, a link degrades, a decision turns into BRAKE, a peer goes silent, a Byzantine sender's first record. Counted once per transition, never per round.                                                                                                           |
| **Event**              | One fact from the simulator, produced once by `RoomEventSource` with a monotonic `seq`. The same events feed the WebSocket and the `/rooms/events` pull; the browser has one ingest path.                                                                                                                                       |
| **Band hold**          | Inside the destination's altitude band, the live plane hands the vertical component of an admitted command back to the flight computer. The reasoner owns the band; the flight computer owns the metres inside it. Applies under BRAKE too: the brake is the horizontal fallback, and the vertical move is verified on its own. |
| **Separation clause**  | Which version of the envelope's separation test the gate uses: `static` (Stage 4 clause), `worstcase` (inflated by `v_max·dt`, sound, brakes near the goal), `reported` (inflated by the neighbour's own reported speed). An operator choice in the Reasoning section.                                                          |
| **Speed**              | Wall-clock pacing of the live loop. Never changes `SIM_DT`, so physics is identical at every setting.                                                                                                                                                                                                                           |

## Failure-selective recovery

The live model is called only when a vehicle's own history crosses a failure
transition. Geometry, the released link, rejoin, and timeout stay deterministic.
[ADR 007](adr/007-failure-selective-recovery.md).

| Term                     | Meaning                                                                                                                                                                                                                                    |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Failure transition**   | The rising edge of one receiver-computed condition: goal progress under 2 m across 50 steps, own link below `PT` (0.94) for 20 steps, or the frozen radio-range residual rejecting a signed report. A peer's proposal is not a transition. |
| **Recovery ballot**      | The 20-step window in which independently triggered vehicles may support one intent. Only a vehicle that crossed its own failure transition has a vote.                                                                                    |
| **Recovery episode**     | The interval after a transition. The reply becomes eligible one decision period later. A missing reply after 10 simulated seconds falls back. The episode is not mission time, and GPU latency is not part of it.                          |
| **Evidence cap**         | The highest authority the local evidence allows. `formation_break` reaches A3 only with a `2F+1` ballot and local stall or link evidence. `suspect_peer` requires a receiver-side residual. The model cannot raise this cap.               |
| **Bounded link release** | An admitted break may drop only the weakest held link, and only when at least `F+1` reliable neighbours remain and separation still holds.                                                                                                 |
| **Deletion arm**         | The deterministic mirror: the same triggers, caps, geometry, and watchdog, with `formation_break` on stall or link failure and `suspect_peer` on a residual. The live model is causal only if this arm loses the held-out bar.             |

## Honest limits (do not overclaim)

From [`integration_spec.md`](../research/integration_spec.md) §9:

- **No arm reaches the destination under `high_jam`** within 1200 steps. The comparison is progress
  rate and safety, not completion. (The dashboard's default scene is `low_jam`, which both modes cross.)
- The `high_jam`-jammed inherited controller **stalls** (progress ≈ 0.00 against 0.98 unjammed). That
  stall is the motivation for the plane, not a bug to patch out of `algo/controller.py`.
- `d_min = 0.15 m` is the largest separation floor compatible with the inherited controller, not a
  physical separation requirement. Under the sound `worstcase` clause the effective floor is
  `d_min + v_max·dt = 1.15 m`, and a converged formation brake-locks at the destination.
- Most measurements used `HonestReasoner`; onboard latency and small-model competence are unmeasured.
- Quorum availability is a few percent — enough to demonstrate the mechanism, too low to carry a
  safety argument. A3 is an exception path, not the normal one.
