# ADR 001 — Ep2 is a second package in this repo, not a fork

- Status: accepted
- Date: 2026-09-03

## Context

Ep1 (`swarm-squad-ep1`) is a published, classroom-facing package: 3D simulator, FastAPI GUI, chat
control, research harness. It is also the artefact behind the IEEE TVT submission, where the LLM is a
single supervisor whose advice is blended into the controller.

The distributed reasoning plane in [`docs/research/`](../../research/)
is a complete Stage 2–6 design with measurements. It reached the simulator by **adding files only**:
it presents Ep1's own `LLMAssistanceController` interface and consumes the existing hook. Stage 6's
whole comparison rests on `algo/controller.py` being the untouched A0 baseline.

We want both reasoning modes selectable in one GUI so they can be compared directly, and we want Ep2
to become its own package eventually.

## Options

1. **Fork the repo.** Cleanest boundary, but the Ep1 controller would drift and the A0 baseline claim
   would stop being verifiable. Also duplicates the simulator, GUI and harness.
2. **Add a mode flag inside Ep1.** No new package. Cheapest now, but Ep1 is a released teaching
   package; loading a Byzantine reasoning plane into it changes what "Ep1" means, and extracting the
   package later means moving code twice.
3. **Two apps on two ports.** A/B by running both. Doubles the operational surface and makes a direct
   toggle impossible, which is the thing we actually want to measure.
4. **Monorepo, second package depending on the first.** One process, one GUI, a mode toggle.

## Decision

Option 4. `src/swarm_squad_ep2/` depends on `swarm_squad_ep1` and adds the CLI
`swarm-squad-ep2`.

- `swarm-squad-ep1` keeps today's GUI, including its Chat Control box. Phase 1 threat-spec and RHS
  fixes land in Ep1 because they are bug fixes, not Ep2 features.
- `swarm-squad-ep2` launches the new channel-based GUI and can A/B central against distributed.
- [`docs/research/`](../../research/) stays the paper harness.
  The promoted plane modules live in the Ep2 package and the experiment scripts import them, so
  `demo_stage6.py` and `test_gate.py` keep reproducing the published numbers.

### The one permitted Ep1 backend change

`get_llm_controller()` is a module-level singleton and `simulation/api.py` calls it directly, so
there is no injection point for an alternative assistance controller. We add
`set_assistance_controller(controller)` next to it. Ep2 installs
`DistributedReasoningPlane` through that seam, which already matches the four-method interface
(`check_agents_needing_assistance`, `request_guidance`, `get_guidance`, `apply_guidance`).

This is deliberately the _only_ Ep1 backend change Phase 2 makes. Copying the simulation loop into
Ep2 was the alternative and it would fork the pipeline we are trying to keep shared.

## Consequences

- The A0 baseline stays literally the same code in both modes, so the Stage 6 comparison remains
  valid rather than merely asserted.
- Ep2 inherits Ep1's algorithms, threat model and V2V channel for free — the reasoning plane
  experiences the same jamming as control traffic, which the architecture requires.
- Ep1 gains one small public function. Its default behaviour is unchanged.
- Publishing Ep2 separately later means splitting the repo, not untangling the code.
