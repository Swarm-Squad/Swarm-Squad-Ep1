# Distributed reasoning plane — research record

One reasoning agent per vehicle, exchanging packed proposal records over the simulator's own
radio, with a deterministic gate on each vehicle deciding whether a proposal or the inherited
controller drives the next step. This folder is the **record**: the Stage 1-6 specifications, the
measured results they were built from, and the figures. The **code** is the package
`swarm_squad_ep2` — `plane/` is the implementation, `research/` is the harness that produced these
numbers.

The inherited control law (`swarm_squad_ep1/algo/controller.py`) is untouched: the plane presents
the simulator's own `LLMAssistanceController` interface. That is what makes it a valid baseline.

## Documents

Each written document carries a dated corrections section recording what a later stage falsified
in it. Corrections are appended, never edited in silently, so the claim and its refutation both
stay readable.

| document                   | fixes                                                                                                    | origin                                                                                              |
| -------------------------- | -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `architecture_spec.md`     | five invariants, layer split, A0-A4 authority hierarchy                                                  | written; figure `results/architecture.png`                                                          |
| `message_interface.md`     | proposal-record wire format, bandwidth budget, graph-robustness requirement                              | written; `results/bandwidth_budget.csv`, `results/topology_robustness.csv`                          |
| `override_spec.md`         | the deterministic gate: envelope, evidence, arbitration, property tests                                  | written; `results/gate_tests.csv`                                                                   |
| `aggregation_spec.md`      | consistency sweep, quorum rule, bounded-influence proposition, W-MSR                                     | written; `results/aggregation_*.csv`, `failure_cases.csv`, `kappa_tradeoff.csv`, `tau_tradeoff.csv` |
| `integration_spec.md`      | what running the plane on the simulator falsified in the four above                                      | **generated** from `results/stage6_*.csv`                                                           |
| `literature_matrix.md`     | 22 prior works on nine capability axes, each verified against its source                                 | **generated** from `results/byzantine_llm_swarm_matrix.csv` and `results/screening/`                |
| `journal-extension-gap.md` | which TVT follow-on sentences are already published, and which public artifacts cannot host the headline | written 21 Oct 2026 from arXiv, OpenAlex, and dataset pages                                         |

Section 9 of `integration_spec.md` states what the measurements do not establish. Read it before
quoting a number.

## Reproducing

```bash
uv sync
uv run swarm-squad-ep2 research demo --n 5 --arm distributed --byzantine agent3 --steps 400
uv run swarm-squad-ep2 research redteam            # Stage 5 failure classes against the gate
uv run pytest tests/test_gate_properties.py -s     # Stage 4 property suite, published trial counts
```

Arms: `baseline` (inherited controller only), `centralised` (one ungated supervisor), `distributed`.
Flags: `--no-jamming --crypto --sep-mode {static,worstcase,reported} --probe-g1 --enforce-g1 --json`.
The demo constructs scenarios exactly as the experiment harness did, so one seed reproduces the
matching row of `results/stage6_grid.csv`.

## Regenerating the generated documents

```bash
uv run --extra research --with tabulate swarm-squad-ep2 research rebuild-docs
```

Both generators read `results/` and rewrite `integration_spec.md` and `literature_matrix.md` in
place. Re-running on an unmodified checkout reproduces the committed files byte for byte; that is
the check that a document has not drifted from its data.
