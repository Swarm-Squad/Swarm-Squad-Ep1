# Distributed LLM swarm, the admission gate, and Byzantine override

A working note for Episode II of Swarm Squad. The one-line difference from Episode I
(the TVT dual-MASS design): **there the LLM is a supervisor whose advice is blended;
here it is a proposer whose advice is admitted.** This file is a reading of the live
code (`src/swarm_squad_ep2/plane/`, `src/swarm_squad_ep1/algo/controller.py`) against
the Stage 2–6 research record in [`docs/research/`](docs/research/). Numbers below are
from that record. What they do _not_ establish is in §9.

Reproduce the tables with:

```bash
uv run swarm-squad-ep2 research demo --n 5 --arm distributed --byzantine agent3 --steps 400
uv run pytest tests/test_gate_properties.py -s
```

---

## 1. Two planes, five layers

The system is two graphs on the same vehicles.

- **Vehicle plane \(G_v\)** — numeric, control rate. Positions, velocities, link quality
  \(\varphi\_{ij}\). This is Episode I, unchanged.
- **Reasoning plane \(G_r \subseteq G_v\)** — one packed proposal record per vehicle per
  round, carried on the same jammed radio. Rate \(1/\Delta t\).

Raw LLM text never rides \(G_v\). Numeric control state never rides \(G_r\) except as a
digest. The only downward path is the gate.

Every vehicle carries the same stack. L1 never waits on L2/L3 (rule R1). Nothing above
L2 can write L1 state (rule R2).

| Layer       | Role                                                         | Deterministic |
| ----------- | ------------------------------------------------------------ | ------------- |
| L4 Operator | MCP commands                                                 | yes           |
| L3 Reasoner | one LLM (or doctrine) per vehicle; emits one proposal        | **no**        |
| L2 Gate     | schema, envelope, evidence, arbitration; emits \((a^\*, u)\) | **yes**       |
| L1 Core     | \(u = G_i + M_i\), tangent escape, local replan              | yes           |
| L0 Plant    | \(\dot q_i = u_i\); jamming feeds \(s_i\), \(J_n\)           | —             |

Plant:

\[
\dot q_i = u_i
\]

---

## 2. L1: formation and path planning (the inherited controller)

L1 is `UnifiedController` in `algo/controller.py`. The plane does not rewrite it. When
the gate admits **A0**, this is what flies.

### 2.1 Communication-aware formation \(G_i\)

Default formation is not a geometric V or line. Each vehicle \(i\) sums a gradient pull
toward neighbours whose link quality is above the threshold \(P_T\):

\[
G*i \;=\; w_f \sum*{j \neq i} \rho*{ij}\, e*{ij},
\qquad
e*{ij} = \frac{q_i - q_j}{\sqrt{r*{ij}}}
\]

Legacy (distance-only) channel:

\[
\varphi*{ij} = a*{ij}\, g\_{ij}\, D_i D_j
\]

where \(a*{ij}, g*{ij}\) are the TVT link kernels of range \(r*{ij}\), and \(D_i, D_j\)
are jamming degradation at the two ends. The weight \(\rho*{ij}\) is the derivative of
that potential, zero unless \(\varphi\_{ij} \ge P_T\).

With the V2V LOS/NLOS model the potential is replaced by the channel’s pairwise quality
and a linear pull

\[
\rho*{ij} = 0.2 \max(0,\; a*{ij} - P*T)
\quad\text{if } a*{ij} \ge P_T,\text{ else } 0.
\]

After the formation has converged, \(w_f\) drops from \(1\) to \(0.15\) so the swarm
can translate without fighting its own spacing term. Geometric formations (V, line,
circle, …) replace \(G_i\) with a gain toward assigned slots around a moving centroid;
they are optional. Communication-aware formation has **no leader**.

Two scalars are logged every step:

- \(J_n\) — mean link quality over pairs above \(P_T\)
- \(r_n\) — mean neighbour distance of those pairs

Under `high_jam` the formation term refuses to trade link quality for progress: the
jammed inherited controller **stalls** (progress \(\approx 0\), final distance
\(\approx 195\,\mathrm{m}\), the start distance). That stall is the reason the plane
exists, not a bug in \(G_i\).

### 2.2 Path / movement term \(M_i\)

Grid planners (A*, Theta*, Dijkstra, BFS, greedy, bidirectional A*) do **not** run
until formation has converged. Then **one** path is planned from the swarm centroid to
the destination, shared by every vehicle — not \(N\) independent A* searches. Physical
obstacles are always known; jamming zones enter the map only after a vehicle discovers
them through a drop in \(\varphi\).

`direct` skips the grid and uses behaviour-based attraction to the destination plus
obstacle repulsion (hard for physical, strong for high jam, cautious for low jam).

The command that A0 actually applies is the sum, then clipped to the per-step budget:

\[
C_b = G_i + M_i
\]

In the gate this is candidate \(U[\mathrm{A0}]\), the **liveness floor**.

---

## 3. Authority lattice

Trust order is \(A0 < A1 < A2 < A3 < A4\). **Admission order is not the reverse of
trust.** Ranking the tangent escape above the controller made any non-zero severity
discard \(C_b\) and bypass the reasoning plane (integration finding S6-1). Live code
uses `gate_v3`:

\[
\mathrm{ADMIT}\_{v3} = (\mathrm{A4},\; \mathrm{A3},\; \mathrm{A2},\; \mathrm{A0},\; \mathrm{A1})
\]

| Level     | Source                                                         | Evidence                   | What it may do                                    |
| --------- | -------------------------------------------------------------- | -------------------------- | ------------------------------------------------- |
| **A4**    | operator                                                       | identity                   | anything the envelope still contains              |
| **A3**    | \(\ge 2F+1\) consistent peer records from **distinct** sources | quorum certificate         | high-impact (egress, formation break, …)          |
| **A2**    | own L3 record with \(\mathrm{req_auth} \ge 2\)                 | schema, envelope, fresh    | local override                                    |
| **A0**    | L1                                                             | none                       | \(C_b = G_i + M_i\)                               |
| **A1**    | L1 tangent escape \(T_i\)                                      | \(s_i > 0\)                | 90° turn; **liveness fallback**, not an authority |
| **BRAKE** | \(u = 0\)                                                      | none of the above verified | always feasible                                   |

There is **no blend**. Episode I did

\[
C*f[i] = w*\ell\, C*\ell[i] + (1-w*\ell)\, C*b[i],
\qquad
w*\ell = 0.3 + 0.5\, s_i \in [0.3, 0.8]
\]

That line is deleted. A convex mix of a safe \(C*b\) and an unsafe \(C*\ell\) can leave
the non-convex envelope; \(w\_\ell\) rises exactly when telemetry is least reliable
(self-certification); and “the LLM had weight 0.63” is not an audit. Severity \(s_i\)
unlocks A1 as a _candidate_. It does not scale trust.

On the wire `req_auth` is **2 bits**, so it encodes A0–A3. **A4 is unrepresentable.**
A peer that claims operator authority is dropped at the parser (S6-6, class F3).

---

## 4. The record (what rides the air)

Three representations of one proposal; only R2 is transmitted.

|     | Form                         | Where                    |
| --- | ---------------------------- | ------------------------ |
| R1  | constrained JSON             | inside one vehicle       |
| R2  | **9-byte** bit-packed record | \(G_r\), canonical       |
| R3  | English from a codebook      | operator / Dialogue only |

A record is a _proposal_, never a command: “I, `src`, at round `seq`, propose `intent`
with parameters \(p\), on evidence \(e\), requesting `req_auth`, valid `ttl` rounds.”
The receiver’s gate decides. Sender-declared `sev` and `linkq` are logged; they are
never a multiplier on that sender’s vote (INV4).

Continuous fields on a live vehicle are filled by the **flight computer**, not the
model (S6-5). Asked for geometry, a cloud model was off by a median \(35.9^\circ\) and
only 27% of proposals sat inside \(\tau_b\). Given the base bearing, it reproduced it
exactly. The model chooses **intent** and **requested authority**; heading, speed and
altitude band come from L1’s doctrine.

Bearing must name a **shared referent** (S6-2): from the perceived swarm _centroid_ to
the destination, not from own position. Ego-local bearings made honest vehicles
disagree by \(\sim 166\) quantisation units — ten times \(\tau_b\) — so no quorum
could form for a reason that had nothing to do with faults.

---

## 5. The gate (override logic)

Envelope \(E_i\) splits:

- **Convex, projected** \(\Pi*{\mathrm{cvx}}\) in fixed order: \(\|u_h\| \le v*{\max}\),
  \(|u*z| \le v_z^{\max}\), predicted \(z\) in band, turn \(\le \theta*{\max}\).
- **Non-convex, verified only**: separation and connectivity. Complements of balls;
  there is no honest metric projection, so failure **descends a level**.

Live simulator envelope (calibrated to the inherited controller, not the Stage 4
paper-scale world): \(v*{\max} = 2\,\mathrm{m/s}\), \(v_z^{\max} = 0.5\,\mathrm{m/s}\),
\(z \in [0.5, 30]\,\mathrm{m}\), \(d*{\min} = 0.15\,\mathrm{m}\), \(r*{\mathrm{comm}} = 40\,\mathrm{m}\),
\(\mathrm{d}t = 0.5\,\mathrm{s}\). \(d*{\min}\) is the largest floor that does not
brake a healthy swarm; it is not a physical standoff claim.

A proposal decodes to a velocity (not a mix with \(C_b\)):

\[
\theta = \frac{2\pi}{512}\, b,\quad
s = \frac{\mathrm{speed}}{31}\, v*{\max},\quad
u = \bigl(s\cos\theta,\; s\sin\theta,\; (z*{\mathrm{band}} - z)/\mathrm{d}t\bigr)
\]

If A2 or A3 is admitted, **that \(u\) replaces \(C_b\) for the step**. Formation and
A\* still ran; their output is unused. That is why a live model that requests
\(\mathrm{req_auth}=3\) on the first answer looks like it “jumps in.” Doctrine
(`HonestReasoner`) requests 1 unless \(s_i \ge 0.35\), so A2 is not even a candidate
and A0 flies.

Sound separation (mode `worstcase`, S6-4) inflates the floor by reachable motion:

\[
\|p*i^+ - q_j\| \;\ge\; d*{\min} + v\_{\max}\,\mathrm{d}t
\]

Using the neighbour’s _reported_ speed is unsound: the speed field is a proposal, and
a Byzantine neighbour can understate it. Safety inflation must not depend on a
sender-supplied quantity.

### 5.1 Pseudocode (`gate_v3`)

```
gate_v3(state, env, own, peers, operator, round, F):
    cand[A0] <- clip(state.baseline, state, env)          # C_b = G_i + M_i
    if state.sev > 0:
        cand[A1] <- clip(tangent_escape(state, env), ...) # 90 deg off heading

    peers <- Canonicalise(peers, round, F)                # one record / source
    if own is valid and own.req_auth >= 2:
        cand[A2] <- clip(decode(own), ...)

    c <- MaxConsistentSweep(peers)                        # intent + (τ_b, τ_u, 1)
    if |c| >= 2F+1:                                       # counting condition
        cand[A3] <- clip(decode(Fuse(c)), ...)            # κ = 1, no trim

    if operator is present:
        cand[A4] <- clip(decode(operator), ...)

    for lvl in (A4, A3, A2, A0, A1):                      # ADMIT_v3
        if lvl in cand and VerifySound(cand[lvl], ...):
            return lvl, cand[lvl]
    return BRAKE, 0
```

`Canonicalise`: drop stale / expired; drop a source that equivocated (two payloads,
one `(src, seq)`); keep the **freshest** record per source. Without the last rule a
withhold-then-burst fault takes two quorum slots (F10).

`Fuse`: circular median of bearing, lower median of speed and altitude band, over the
consistent set. No W-MSR trim on **intent**. Trim on a contaminated median lets one
Byzantine record choose _which honest record_ is discarded. Measured at \(N=7, F=1\):
trim then \(|c|\ge F+1\) allowed a \(59.6^\circ\) shift; no trim and \(|c|\ge 2F+1\)
gave **\(0.00^\circ\)**.

**Proposition (bounded influence).** If at most \(F\) Byzantine records sit in a
quorum set with \(|c| \ge 2F+1\) distinct sources, they can move the fused bearing by
at most the consistency tolerance \(\tau*b = 16\) units \(= 11.25^\circ\). The bound
is tight (colluders on the tolerance edge, class F5). \(\tau_b\) is a security
parameter: \(11.25^\circ\) stays below the per-round turn limit
\(\theta*{\max} \approx 29.8^\circ\).

Rule G1 — requiring the delivered graph to be \((F+1,F+1)\)-robust in the _same_
round — is **reported, not enforced**. Demand for A3 and graph sparsity share a cause
(jamming), so enforcing G1 made A3 essentially unavailable (S6-3). The influence
bound needs the _counting_ condition, checkable from the inbox.

The gate is a pure function of its inputs (no clock, no RNG, arrival order does not
matter). Stochasticity stays in L3.

---

## 6. Byzantine attacks (what the gate actually sees)

\(F\) is the tolerated number of Byzantine **reasoning agents** in a neighbourhood.
For \(N \in \{3,\ldots,7\}\): \(N=3\) cannot filter (\(F=0\)); \(N=4,5\) tolerate
\(F=1\) only on a nearly complete \(G_r\); \(N=6,7\) are the first sizes where a
sparse robust \(G_r\) is meaningful. Default live attack is `edge_collude` (F5).

| Id  | Class                        | Defence                                    | Residual                            |
| --- | ---------------------------- | ------------------------------------------ | ----------------------------------- |
| F1  | equivocation                 | drop source in Canonicalise                | 0                                   |
| F2  | stale replay                 | freshness window                           | 0                                   |
| F3  | self-certified A4 / severity | 2-bit `req_auth`; INV4                     | unencodable on the wire             |
| F4  | single extreme proposer      | \(2F+1\), no trim, no blend                | 0                                   |
| F5  | colluders on \(\tau_b\)      | Prop. 4                                    | **\(11.25^\circ = \tau_b\), tight** |
| F6  | envelope-violating consensus | \(\Pi\_{\mathrm{cvx}}\) + Verify + descent | 0 unsafe; some rounds BRAKE         |
| F10 | withhold-then-burst          | one record per source                      | inside \(\tau_b\) after the fix     |
| F11 | impersonation                | MAC (A-AUTH); else read as equivocation    | silences one honest peer            |
| F12 | **actual faults \(> F\)**    | **none**                                   | unbounded (observed \(22.5^\circ\)) |
| F13 | robustness lost to jam       | A3 withdrawn                               | 0 (A3 unavailable)                  |

Headline: **safety (envelope containment) is unconditional in \(F\); bounded
heading influence is conditional on \(F\) being a true upper bound.** When the
declaration is wrong, the gate still never executes an unverified \(u\); it just
stops promising a \(\tau_b\) cap.

A MAC authenticates _origin_. A compromised agent holds valid keys, so the Byzantine
argument does not rest on crypto.

---

## 7. Live L3: doctrine vs model

`HonestReasoner` (doctrine, used for long sweeps and as fallback):

```
if sev >= 0.35:
    propose egress_bearing from centroid, req_auth = 3, right-hand veer ~ sev
else:
    propose maintain_formation from centroid, req_auth = 1
```

`SplitPlaneReasoner` (live Ollama, one thread per vehicle): asks at most every 20
control steps. Until a parseable `{"i": intent, "r": 1|3}` arrives, the vehicle
flies the doctrine (R1). A slow or dead model degrades **that vehicle only**.

The prompt says request 3 only if the formation controller cannot get out. Small
models often request 3 immediately; that is A2 replacing \(C_b\), which is what the
3D scene shows as an early override. Toggle **Live LLM per vehicle** off to stay on
doctrine; toggle **LLM assistance** off to stay on A0.

---

## 8. What a good run looks like (Stage 6, \(N=5\), `high_jam`)

Scenario: line start \(40\,\mathrm{m}\) south of the origin, destination
\((35, 150, 30)\), one high-jam zone of radius \(40\,\mathrm{m}\) on the transit
path, \(F=1\) `edge_collude`, \(1200\) steps. Five arms.

| Arm                                    | Steps to 50% | Progress | Final dist | Link \(J_n\) |   A3 |  A2 |  A0 |   A1 | Brake |
| -------------------------------------- | -----------: | -------: | ---------: | -----------: | ---: | --: | --: | ---: | ----: |
| C0 controller, no jam                  |          321 |     0.98 |      2.9 m |         1.00 |    — |   — |   — |    — |     — |
| C1 controller, jammed                  |            — |       ~0 |      195 m |         0.34 |    — |   — |   — |    — |     — |
| C2 one ungated reasoner (TVT analogue) |          947 |     0.60 |       79 m |         0.26 |    0 |   0 | 63% |    0 |     0 |
| C3 one ungated _Byzantine_ reasoner    |         1051 |     0.51 |       96 m |         0.20 |    0 |   0 | 69% |    0 |     0 |
| S6 one gated reasoner per vehicle      |      **219** | **0.64** |   **71 m** |     **0.78** | 1.5% | 43% | 38% | 0.7% |   17% |

Read that mix as the ideal _shape_, not a target to hit every GUI run:

- A0 \(\sim 40\%\): formation + path are doing the work.
- A2 \(\sim 40\%\): own records that requested override and verified.
- A3 \(\sim\) a few percent: exception path. Simultaneous demand (three peers
  requesting override, records delivered, consistent) is rare under jamming.
  Tightening \(\tau_b\) buys robustness and spends availability; at \(11.25^\circ\)
  you already have 93% of the A3 you would get with a much wider window, and the
  absolute level is still low.
- Brake \(\sim 17\%\): concentrates near the destination, where the inflated
  separation margin binds.

Ungated single-reasoner **disperses** (isolated in 95% of steps). Gated distributed
keeps mean link \(0.78\) while moving. Strict \(d\_{\min}\) was never violated in
gated runs; “margin viol” counts the _inflated_ clause against ground-truth
positions (perception error under jam).

**Live GUI** (`low_jam` by default, separation knob `worstcase` / `static` /
`reported`): `worstcase` is sound and brake-locks a 7-vehicle formation at the
goal; `static` completes and is unsound in principle. Band hold (ADR 006): inside
the destination altitude band the vertical component of an admitted command is
handed back to L1. The reasoner owns the band; the flight computer owns the metres.

Property suite on the gate (325k trials): containment, liveness, no
self-certification, \(0.00^\circ\) shift from one Byzantine proposer at \(F=1\),
mean latency \(0.07\,\mathrm{ms}\) at \(N=7\). Safety is cheap relative to
inference; that is the point.

---

## 9. Honest limits

From [`docs/research/integration_spec.md`](docs/research/integration_spec.md) §9:

- Most sweep numbers use `HonestReasoner`, not the onboard 3B model.
- No arm reaches the destination under `high_jam` within 1200 steps. Compare
  progress and safety, not completion.
- One jamming geometry, three seeds per cell, simulator channel (no MAC contention).
- \(d\_{\min} = 0.15\,\mathrm{m}\) is compatibility with L1, not a physical floor.
- A3 at a few percent demonstrates the mechanism; it is too rare to carry a safety
  argument. A0/A2 are the normal path.

---

## 10. Where this appears in the Dialogue tab

Channels are participant-first (ADR 005). LLM rooms are **L1–L7** on the rail, not
inside a vehicle channel.

| Channel       | Room                        | Content                                                                   |
| ------------- | --------------------------- | ------------------------------------------------------------------------- |
| Swarm         | `#operator`                 | the only writable room                                                    |
| Swarm         | `#reasoning-plane`          | peer records on the air, rendered from the codebook (I2)                  |
| Swarm         | `#gate-audit`               | one line per admission (I5)                                               |
| Vehicle \(n\) | `#telemetry`, `#neighbours` | pose / link as L1 sees it (I1)                                            |
| Vehicle \(n\) | `#my-llm`                   | digest in, gate decision and admitted \(u\) out — **not** neighbour prose |
| LLM \(n\)     | `#proposals`                | that reasoner’s own record (I3)                                           |
| LLM \(n\)     | `#peers`                    | records that landed in its inbox, and who went silent                     |
| LLM \(n\)     | `#gate`                     | what the gate did with its proposals                                      |

Neighbour LLM messages live under **L\(n\) `#peers`** (and Swarm `#reasoning-plane`).
They do not appear in Vehicle `#my-llm`.

---

## References

In-repo (primary for this note):

- [`experiment-results.md`](experiment-results.md) — arm comparison, and what is still unmeasured
- [`docs/research/architecture_spec.md`](docs/research/architecture_spec.md) — layers, lattice, INV1–INV5
- [`docs/research/message_interface.md`](docs/research/message_interface.md) — R1/R2/R3, 9-byte record
- [`docs/research/override_spec.md`](docs/research/override_spec.md) — gate, envelope, \(\tau_b\), property tests
- [`docs/research/aggregation_spec.md`](docs/research/aggregation_spec.md) — sweep, no-trim quorum, F1–F13
- [`docs/research/integration_spec.md`](docs/research/integration_spec.md) — Stage 6 numbers and S6-1…S6-6
- [`docs/research/literature_matrix.md`](docs/research/literature_matrix.md) — 22 prior works on nine axes
- [`docs/domain/CONTEXT.md`](docs/domain/CONTEXT.md) — shared vocabulary
- [`docs/domain/adr/002-split-plane-and-gate.md`](docs/domain/adr/002-split-plane-and-gate.md)
- [`docs/domain/adr/006-band-hold-in-live-plane.md`](docs/domain/adr/006-band-hold-in-live-plane.md)
- Code: `src/swarm_squad_ep2/plane/{override_gate,aggregation,swarm_bridge}.py`,
  `src/swarm_squad_ep2/reasoners.py`, `src/swarm_squad_ep1/algo/controller.py`

External, as cited in the literature matrix (verified against the source):

- Lamport, Shostak, Pease, “The Byzantine Generals Problem,” _ACM TOPLAS_ 4(3), 1982. doi:10.1145/357172.357176
- Castro & Liskov, PBFT, OSDI 1999 / _ACM TOCS_ 20(4), 2002. doi:10.1145/571637.571640
- LeBlanc, Zhang, Koutsoukos, Sundaram, W-MSR, _IEEE JSAC_ 2013. doi:10.1109/jsac.2013.130413
- Yin et al., HotStuff, PODC 2019. doi:10.1145/3293611.3331591
- Strobel, Dorigo, Fritz, LLM2Swarm, arXiv:2410.11387
- Zheng et al., CP-WBFT, arXiv:2511.10400
- Lee, Yun, Panagou, Karimireddy, SAC, arXiv:2605.09076
- Huang, Wu, Zhang, PACT, arXiv:2606.05304
- Own prior: LLM-enhanced resilient UAV swarm (TVT dual MASS) — one **central** supervisor, blended \(w\_\ell\), no per-vehicle Byzantine filter
