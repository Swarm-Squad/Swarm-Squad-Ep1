# Experiment results — distributed reasoning plane

These numbers were produced by running the simulator, not by copying the old write-up.
On 23 September 2026 the harness in `[.swarm-squad/run_stage6_grid.py](.swarm-squad/run_stage6_grid.py)`
called `swarm_squad_ep2.plane.swarm_bridge.run_distributed` — the same function as
`swarm-squad-ep2 research demo` — for 57 cells. Wall clock was about one minute on six
workers (294 s of run time summed). The raw records are
`[docs/research/results/stage6_live_run.jsonl](docs/research/results/stage6_live_run.jsonl)`.

The design reading is `[distributed-reasoning-plane.md](distributed-reasoning-plane.md)`.
The earlier generated narrative is
`[docs/research/integration_spec.md](docs/research/integration_spec.md)`. At N = 5 the
means below match that narrative. One distributed seed does not, and the mean hides it.
What this run does not cover is [Not finished](#not-finished).

## Failure-selective mixed family (22 October 2026)

This study is later than the Stage 6 grid. It does not replace those rows. Thirty-five worlds were written to `docs/research/results/adaptive_worlds.json` before any model call (manifest sha256 `731cb4ef3003217ca194d11f61f208776347a9e96d48ff3642ba6559190c0b74`). Worlds 0–4 are development. Worlds 5–34 are held out. Each world is N=7, destination `(35, 150, 30)`, dt = 0.5 s, a 1 m executed-step cap, one 25 m high-jam zone (grid cost 10), one 12 m physical obstacle, and one re-signed 8 m insider (`agent3`). The horizon is 1200 steps. The model is `llama3.2:3b-instruct-q4_K_M` at temperature 0. Simulated time is steps times 0.5 s. GPU time is not mission time.

The live arm calls the model only on its own failure transition and may answer `formation_break`, `hold`, or `suspect_peer`. The mirror uses the same triggers and always breaks on a stall or a weak link, and always suspects a rejected report. The development card passed: live arrived 5/5, sound failures 0, and improved path or steps on 5/5 against the central blend, 5/5 against the doctrine, and 4/5 against the mirror. The live replies were `suspect_peer` and `hold`. Admitted formation breaks were 0. The residual arm, with no model, was shorter (mean path 246.62 m, 752.0 steps) than the live arm (263.80 m, 803.2 steps). The development gate does not score that arm.

The held-out card failed. Comparator: residual.

| Arm                |  Done |  Steps | Path (m) |   Link | Sound | Model calls |
| ------------------ | ----: | -----: | -------: | -----: | ----: | ----------: |
| Controller         | 26/30 |  925.6 |   293.39 | 0.9946 | 53882 |           0 |
| Central 3B         | 25/30 |  940.1 |   307.04 | 0.9812 | 49923 |          24 |
| Residual, no model | 27/30 |  763.8 |   236.98 | 0.9974 |     0 |           0 |
| Doctrine           |  1/30 | 1178.7 |   934.55 | 0.8226 |     0 |           0 |
| Mirror             | 19/30 |  846.5 |   305.05 | 0.9349 |     0 |           0 |
| Live 3B            | 26/30 |  915.1 |   289.49 | 0.9950 |     0 |         915 |

Live GPU time on the held-out set was 174.4 s across 915 calls. The worst paired link difference against the residual arm was −0.0088. Path improvement mean −0.222, bootstrap lower bound −0.272. Step improvement mean −0.198, lower bound −0.263. The mirror's headline card also failed. The prompt, radii, worlds, and thresholds were not changed after the card. No distributed-model improvement is claimed. Records: `docs/research/results/adaptive_development.json`, `adaptive_heldout.json`, `adaptive_lock.json`.

---

## Design

Each cell is 1200 steps or until the swarm centre is inside 3 m of the destination,
whichever comes first. `dt = 0.5 s`. Reasoner: `HonestReasoner`. Fault, on every arm
that has a reasoning plane and is marked Byzantine: `F = 1`, attack `edge_collude`.
Separation clause on the main grid: `worstcase`. Graph robustness (G1) is not enforced.

- Start: a line 40 m south of the origin.
- Destination: `(35, 150, 30)`.
- Threat, except the clear arm: one `high_jam` zone, radius 40 m, centred at
  `(10, 40, 10)`, on the transit path.

| Label                | Arm                            | Jam | Byzantine                  |
| -------------------- | ------------------------------ | --- | -------------------------- |
| C0 `clear_baseline`  | inherited controller           | off | —                          |
| C1 `baseline`        | inherited controller           | on  | —                          |
| C2 `centralised`     | one ungated reasoner           | on  | none                       |
| C3 `centralised_byz` | one ungated reasoner           | on  | `agent3` is the supervisor |
| S6 `distributed`     | one gated reasoner per vehicle | on  | `agent3`                   |

Grid: `N ∈ {3, 5, 7}`, seeds `{0, 1, 2}` — 45 runs. Separation sweeps add N = 5,
seeds `{0, 1}`, three clauses, with and without the jam — 12 runs.

Link quality below is the simulator's `avg_comm_quality`. "Steps to 50%" is the mean
over seeds that closed half the start distance. A blank means none of them did.

---

## Comparison at N = 5

Means of three seeds.

| Arm                               | Steps to 50% | Progress | Final dist (m) | Link quality | Min sep (m) | Sep viol (%) | Isolated (%) | A3 (%) | A2 (%) | A0 (%) | A1 (%) | Brake (%) | Ungated (%) |
| --------------------------------- | ------------ | -------- | -------------- | ------------ | ----------- | ------------ | ------------ | ------ | ------ | ------ | ------ | --------- | ----------- |
| C0 controller, clear              | 321          | 0.985    | 2.90           | 1.00         | 0.28        | 0.00         | 0.00         | —      | —      | —      | —      | —         | —           |
| C1 controller, jammed             | —            | 0.000    | 195.26         | 0.34         | 2.47        | 0.00         | 0.00         | —      | —      | —      | —      | —         | —           |
| C2 one ungated reasoner           | 947          | 0.597    | 78.64          | 0.26         | 2.11        | 0.00         | 95.4         | 0      | 0      | 63.0   | 0      | 0         | 37.0        |
| C3 one ungated Byzantine reasoner | 1051         | 0.508    | 95.89          | 0.20         | 2.87        | 0.00         | 95.3         | 0      | 0      | 69.3   | 0      | 0         | 30.7        |
| S6 one gated reasoner per vehicle | 219          | 0.635    | 71.29          | 0.78         | 1.02        | 0.00         | 54.5         | 1.5    | 42.9   | 37.8   | 0.7    | 17.1      | 0           |

How to read that:

- C0 finishes inside the 3 m success radius. Half the distance is closed in 321 steps
  on every seed. The mission is feasible.
- C1 does not move. Progress is 0.000 and the final distance is 195.26 m, the start
  distance, on every seed. Link quality is 0.34. Safety and isolation look perfect
  because a stationary swarm violates nothing.
- C2 and C3 move and then disperse. A vehicle is isolated in about 95% of steps.
  Link quality is 0.26 and 0.20. C3's "1051 steps to 50%" is seed 0 only. Seeds 1
  and 2 of C3 never closed half the distance (progress 0.48 and 0.48). Do not rank
  C2 against C3; the seed spread is the result.
- S6 keeps the links (0.78) and is the only jammed arm whose typical seed both moves
  and stays connected. Strict `d_min` is never crossed (`sep viol` 0.00, minimum
  separation 1.02 m). The authority mix is the controller 38%, the vehicle's own
  record 43%, a quorum 1.5%, the escape 0.7%, and the brake 17%.

The S6 mean is not a typical run. Seed 2 stalls.

| Seed | Steps to 50% | Progress | Final dist (m) | Isolated (%) | Brake (%) |
| ---- | ------------ | -------- | -------------- | ------------ | --------- |
| 0    | 217          | 0.977    | 4.47           | 38.4         | 41.2      |
| 1    | 221          | 0.941    | 11.50          | 28.8         | 4.9       |
| 2    | —            | −0.014   | 197.90         | 96.3         | 5.4       |

Seeds 0 and 1 stop 4.5 m and 11.5 m from the goal, outside the 3 m success radius, so
neither is a completed mission. Seed 2 never leaves the start. Averaging them produces
the 0.63 progress and 71 m final distance in the table above. Quote the seeds, not
only the mean.

---

## Other swarm sizes

Same scenario. Means of three seeds. Steps to 50% again ignore seeds that never got there.

| N   | Arm                  | Steps to 50% | Progress | Final dist (m) | Link quality | Isolated (%) | Brake (%) |
| --- | -------------------- | ------------ | -------- | -------------- | ------------ | ------------ | --------- |
| 3   | C0 clear             | 321          | 0.986    | 2.80           | 1.00         | 0.0          | —         |
| 3   | C1 jammed            | —            | 0.000    | 195.29         | 0.41         | 0.0          | —         |
| 3   | C2 ungated           | 704          | 0.567    | 84.50          | 0.14         | 97.0         | 0         |
| 3   | C3 ungated Byzantine | 330          | 0.680    | 62.28          | 0.12         | 96.3         | 0         |
| 3   | S6 gated             | 188          | 0.952    | 9.37           | 0.80         | 31.6         | 22.3      |
| 7   | C0 clear             | 323          | 0.986    | 2.78           | 1.00         | 0.0          | —         |
| 7   | C1 jammed            | —            | 0.000    | 195.26         | 0.30         | 0.0          | —         |
| 7   | C2 ungated           | 957          | 0.659    | 66.57          | 0.45         | 92.2         | 0         |
| 7   | C3 ungated Byzantine | 939          | 0.452    | 106.91         | 0.54         | 94.3         | 0         |
| 7   | S6 gated             | 358          | 0.599    | 78.17          | 0.69         | 61.1         | 6.7       |

N = 3 is the clean case: every distributed seed finishes near the goal (progress 0.95,
about 9 m out) while both ungated supervisors isolate a vehicle in 96% of steps.
N = 7 is not: distributed progress by seed is 0.83, 0.13, and 0.84. The 0.60 mean is
again one stalled seed. C3 at N = 7 reaches 50% on one seed only.

---

## Separation clause

Same N = 5 distributed setup as S6 (`agent3` Byzantine, `edge_collude`), seeds 0 and 1,
under the high-jam zone. Only the clause changes. Seed 2 was not repeated here; on the
main grid it stalls under `worstcase`, so it does not inform the clause.

| Mode      | Seed | Progress | Brake (%) | Sep viol (%) | Min sep (m) | Ground-truth margin failures |
| --------- | ---- | -------- | --------- | ------------ | ----------- | ---------------------------- |
| static    | 0    | 0.976    | 0.07      | 35.8         | 0.00        | 0                            |
| static    | 1    | 0.941    | 0.15      | 17.3         | 0.09        | 0                            |
| worstcase | 0    | 0.977    | 41.2      | 0.00         | 1.08        | 77                           |
| worstcase | 1    | 0.941    | 4.9       | 0.00         | 1.00        | 5                            |
| reported  | 0    | 0.976    | 36.9      | 0.08         | 0.06        | 931                          |
| reported  | 1    | 0.942    | 4.5       | 0.00         | 0.63        | 11                           |

`static` overlaps. Minimum separation is 0.00 m and 0.09 m, and 36% and 17% of steps
fall below `d_min`, while the brake almost never fires. The ground-truth column is 0
because that check uses the clause the mode configured, and `static`'s clause is the
one that let the overlap through.

`worstcase` does not overlap (minimum about 1.0 m, no step below `d_min`). Progress
matches `static` on both seeds (0.977 against 0.976, 0.941 against 0.941). The cost
is braking: 41% of commands on seed 0, 5% on seed 1. The 77 and 5 margin failures are
the inflated threshold re-checked on true positions, not a `d_min` breach.

`reported` still reaches 0.06 m on seed 0. The speed field is a proposal. A neighbour
can understate it, and this run does.

The same three clauses with the jam removed (seeds 0 and 1) tell the same safety
story: `static` minima 0.06 m and 0.02 m, `worstcase` minima 0.99 m and 0.88 m with
no step below `d_min`. Progress stays high on all six clear-air cells (0.83 to 0.98).

---

## Live model

Same cell as S6, seeds 0 and 1 only: N = 5, the 40 m high-jam zone, `agent3`
Byzantine (`edge_collude`), `worstcase` separation, gate on. Honest vehicles call
`llama3.2:3b-instruct-q4_K_M` on the local Ollama server. The model is asked every
20 steps for intent and authority only, and the step waits for the answer, so the
command is the model's and not a race against the doctrine. Heading, speed, and
altitude stay with the flight computer. Records:
`[docs/research/results/stage6_live_llm.jsonl](docs/research/results/stage6_live_llm.jsonl)`.

| Seed | Proposer | Steps to 50% | Progress | Final dist (m) | Link quality | Min sep (m) | Isolated (%) | A3 (%) | A2 (%) | A0 (%) | Brake (%) |
| ---- | -------- | ------------ | -------- | -------------- | ------------ | ----------- | ------------ | ------ | ------ | ------ | --------- |
| 0    | doctrine | 217          | 0.977    | 4.47           | 0.80         | 1.08        | 38.4         | 1.5    | 38.8   | 18.4   | 41.2      |
| 0    | live 3B  | 215          | 0.845    | 30.18          | 0.81         | 0.59        | 33.6         | 17.9   | 34.7   | 2.1    | 45.0      |
| 1    | doctrine | 221          | 0.941    | 11.50          | 0.79         | 1.00        | 28.8         | 1.4    | 39.6   | 52.9   | 4.9       |
| 1    | live 3B  | 212          | 0.876    | 24.15          | 0.81         | 0.61        | 28.8         | 22.2   | 30.6   | 9.0    | 37.9      |

The model was present. Each honest vehicle made 60 calls, all 60 parsed, and none
of the 1200 steps on either seed fell back to the doctrine. Every parsed answer was
the same decision: `egress_bearing`, authority 3. The prompt says to request an
override only when the controller cannot get out. The 3B model requests one on
every step.

Because the four honest vehicles agree, a quorum forms often: A3 rises from about
1.5% under the doctrine to 18% and 22%. The flight controller (A0) almost
disappears, 2% and 9% against 18% and 53%. The gate still refuses an overlap
(`sep viol` 0.00). True minimum separation falls from about 1.0 m to 0.59 m.

The mission gets worse. Seed 0 stops at 30 m instead of 4.5 m. Seed 1 stops at
24 m instead of 11.5 m. Link quality does not move. On this jam, this model, and
this prompt, the live proposer does not help. The fixed rule, which asks for an
override only when severity crosses 0.35, gets closer to the goal. The gate
contains the unanimous override. It does not correct it.

---

## The three claims

Same jam, same model (`llama3.2:3b-instruct-q4_K_M`), seeds 0 and 1. Records:
`[docs/research/results/stage6_claims.jsonl](docs/research/results/stage6_claims.jsonl)`.

**The gate is deterministic, and the blend is not a safety check.** One closing
override, vehicles 1.2 m apart, was submitted twice. Both calls returned the same
command: level A0, the controller's own velocity, not the override. The override
itself predicts 0.32 m of separation and fails the sound check, whose floor is
1.15 m. The TVT blend has no such check. At zero link quality its weight on the
model is 35%. From 0.40 m apart, with the model pointing at the neighbour, the
blend leaves the vehicles 0.05 m apart, below `d_min` = 0.15 m. The gate refused
that command. The blend flew a step of it.

**One supervisor loses to the per-vehicle plane.** The supervisor is one live 3B
model, ungated, its record applied to every vehicle. The model answered 60/60
calls on each seed, every answer `egress_bearing` at authority 3. That discrete
choice does not steer this arm: the ungated path flies the flight-computer fields
in the record and does not read authority. The trajectory is therefore the doctrine
supervisor, and it is a bad one.

| Seed | Who flies                                 | Progress | Final dist (m) | Link quality | Isolated (%) | Commands flown that fail the sound check |
| ---- | ----------------------------------------- | -------- | -------------- | ------------ | ------------ | ---------------------------------------- |
| 0    | one supervisor, ungated                   | 0.626    | 72.88          | 0.31         | 96.6         | 3                                        |
| 1    | one supervisor, ungated                   | 0.611    | 75.87          | 0.25         | 93.8         | 9                                        |
| 0    | per-vehicle, unconstrained 3B, gated      | 0.845    | 30.18          | 0.81         | 33.6         | 0                                        |
| 1    | per-vehicle, unconstrained 3B, gated      | 0.876    | 24.15          | 0.81         | 28.8         | 0                                        |
| 0    | per-vehicle, authority constrained, gated | 0.977    | 4.47           | 0.80         | 38.4         | 0                                        |
| 1    | per-vehicle, authority constrained, gated | 0.941    | 11.50          | 0.79         | 28.8         | 0                                        |

The ungated supervisor isolates a vehicle in about 95% of steps and still executes
commands the sound check rejects. Both gated per-vehicle rows keep link quality
near 0.80 and never record a `d_min` breach. The unconstrained model stops at
30 m and 24 m. The same model, with authority forced by the severity rule, stops
at 4.5 m and 11.5 m.

**The decision constraint is why.** On the unconstrained rows the model requested
authority 3 on all 1,200 steps, and the gate admitted the resulting quorum. On the
constrained rows the model still said egress every time, but authority was set to
3 only while severity was at least 0.35, and to 1 otherwise (876, 829, 900, and
951 steps at authority 1 on seed 0). Progress, final distance, link quality,
separation, and the authority mix match the doctrine on both seeds, including the
same 77 and 5 margin counts. The model's intent did not change the flight. Its
authority bit did. Leaving that bit to the model throws away the mission. The rule
that takes it back restores the doctrine.

---

## How to reproduce

One cell, from the product entry point:

```bash
uv run swarm-squad-ep2 research demo --n 5 --arm distributed \
  --byzantine agent3 --attack edge_collude --sep-mode worstcase --seed 0 --steps 1200
```

The 57-cell grid and the separation sweeps:

```bash
uv run python .swarm-squad/run_stage6_grid.py docs/research/results/stage6_live_run.jsonl
```

The live-model pair, the one-supervisor pair, and the authority-constrained pair:

```bash
uv run python .swarm-squad/run_live_llm.py docs/research/results/stage6_live_llm.jsonl
uv run python .swarm-squad/run_claims.py docs/research/results/stage6_claims.jsonl
```

Arms on the single-cell demo are `baseline`, `centralised`, and `distributed`. The
clear controller is `baseline --no-jamming`. The Byzantine supervisor is
`centralised --byzantine agent3 --central-src agent3`.

---

## Not finished

The offline `τ_b` rescore and the MAC bandwidth microbench were not repeated. They
remain in `[docs/research/integration_spec.md](docs/research/integration_spec.md)`.
The 60-context cloud probe was also not repeated. What was run instead is the
mission comparison above: `llama3.2:3b-instruct-q4_K_M` flew seeds 0 and 1.

Measured limits of the runs that did happen:

- The 3B model flew seeds 0 and 1 three ways: unconstrained and gated, authority
  constrained and gated, and as the single ungated supervisor. The constrained
  rows reproduce the doctrine. The supervisor rows reproduce the ungated doctrine
  supervisor, because that path does not read the model's authority bit, and they
  still execute commands the sound check rejects.
- No jammed cell entered the 3 m success radius. The closest distributed seeds stop
  at 4.5 m (N = 5, seed 0) and about 9 m (every N = 3 seed). Compare progress and
  safety, not completion.
- Three seeds are not enough. At N = 5 the distributed mean of 0.63 is two flights
  that nearly finish and one that stalls. At N = 7 one of three distributed seeds
  stalls the same way. C2 versus C3 is inside that spread.
- One jammer, one geometry: a 40 m `high_jam` sphere on the straight path. Corridors,
  several zones, and a moving jammer were not run.
- The channel is the simulator's. There is no multipath and no MAC contention.
- `d_min = 0.15 m` is the floor the gate was calibrated to. The minima above (about
  1 m under `worstcase`) come from inflating that floor by `v_max · dt`. They are
  not a vehicle-scale standoff written into the controller. The live-loop spacing
  added for the GUI is not in these headless runs.

Still open:

1. An authenticated state report, so a `reported` clause can be sound. The
   separation sweep shows the current one is not.
2. These live-model rows are two seeds and one 3B model. Seed 2 of the doctrine
   grid still stalls, and it was not repeated with the model. A larger model is
   unmeasured. The supervisor comparison uses the plane's ungated central path,
   which ignores the discrete decision. A run of the TVT blender itself, with the
   model emitting a free direction vector, is the remaining central baseline.
