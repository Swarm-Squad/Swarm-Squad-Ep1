# RHS Panel Audit (Ep1)

This audit covers Ep1's single-column dashboard, which is unchanged. Ep2's dashboard reorganizes the
same controls into three tabs and reuses Ep1's `app.js` by element id, so every finding and fix below
carries over to it; the id contract is pinned by `test_ep2_shell_keeps_every_id_ep1_binds`.

**Ep2 status of the clutter finding (2026-09-03): resolved.** The one open item from this audit,
"the column is unusable: readouts and knobs compete for 380 px", is closed in Ep2 by the rail
accordion (Run / Threats / Reasoning / Playback, open state remembered) with Start/Stop/Reset pinned,
and by moving every read-only readout to The Debrief. See ADR 004 and the
[dashboard guide](../guide/digital-dialogue.md). Ep1's own page keeps the single column.

Every control in the right-hand panel was exercised against the live pair
(GUI `:5000`, simulation API `:5001`) and checked two ways: does the action reach the backend, and
does the readout reflect what the backend actually holds. A control that changes nothing, or a
readout that contradicts the backend, counts as a defect.

Acceptance criteria AC-U1..AC-U7 in [`threat-behaviors.md`](threat-behaviors.md#6-right-hand-gui-panel).

## Defects found and fixed

### 1. Formation and Path Algorithm were no-ops while the simulation was stopped

`applyAlgorithmChange` in [`app.js`](../../src/swarm_squad_ep1/gui/static/js/app.js) began with
`if (!App.simulationRunning) return;`, so a selection made before pressing Start never reached
`/simulation/algorithm`. Meanwhile `updateRuntimeAlgorithmStatus` renders `current.*` from the
server, so the Active Runtime box kept reporting the old algorithm while the dropdown showed the new
one — the panel contradicted itself.

Measured before the fix: selecting V-Formation + Theta* left the server on
`communication_aware` / `astar` and the box on "Communication-Aware / A* (A-Star)".

Fixed by always posting the change. The backend already supported it while stopped
(`set_formation_type` / `set_path_algorithm` are not gated on the run loop), and the crypto dropdown
was already doing exactly this. After the fix the server reports `v_formation` / `theta_star` and the
box reads "Formation: V Formation, Path: Theta\* (Path Smoothing)".

Regression test: `test_algorithm_selection_is_applied_while_stopped`.

### 2. Dashboard assets were served without cache-busting

`index.html` referenced `/static/js/app.js` with no version, so browsers kept executing a cached
bundle after the file changed. This is what made defect 1 look unfixable: the server was serving
corrected JavaScript while the page ran the previous build.

Fixed by fingerprinting the bundled JS/CSS with their newest mtime and rendering
`?v={{ asset_version }}` into the script tags. `index.html` is already Jinja2-rendered, so this needs
no build step.

Regression test: `test_dashboard_assets_are_cache_busted`.

### 3. `POST /simulation/stop` returned before results were finalized

The run loop computes `duration_seconds`, `completed` and the run averages _after_ it observes
`simulation_running == False`, and it ticks at 100 ms. `stopSimulation()` fetched
`/simulation/results` immediately after the stop call, so it read a half-written result: the results
modal announced "Simulation in progress..." with `Duration 0.0s` for a run that had just ended.

Fixed in [`api.py`](../../src/swarm_squad_ep1/simulation/api.py) by having `stop` wait (bounded at
2.5 s) for finalization and report `results_finalized`. This fixes every client, not just the GUI.

Measured after the fix on a 26-step run: modal reads "Simulation Stopped", `Duration 24.5s`,
`Avg Jn 0.9967`, against backend `completed: true, duration_seconds: 24.46`.

Regression tests: `test_stop_waits_for_results_to_be_finalized`,
`test_stop_is_idempotent_when_not_running`.

## Verified working

| Area                                   | Evidence                                                                                                                                                                   |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Page load                              | No console errors, no failed requests                                                                                                                                      |
| Status dots (Sim / LLM / DB / MAVLink) | All render from `/health`                                                                                                                                                  |
| Collapsible sections                   | Agents, Jamming, Spoofing, Attack Metrics, LLM Context, Algorithm all expand                                                                                               |
| Comm model select                      | Posts to `/simulation/v2v_channel`; LOS/NLOS sub-block hides for `legacy`, returns for `v2v_channel`                                                                       |
| Crypto toggle + algorithm              | Post to `/simulation/crypto_auth`; all three algorithms switch; Verified/Rejected and sign/verify timings move under load                                                  |
| LLM Assistance toggle                  | Round-trips `/simulation/llm_assistance`                                                                                                                                   |
| Add jamming zone                       | Modal creates `physical`, `low_jam`, `high_jam`; type preserved server-side; sphere appears in 3D                                                                          |
| Add spoofing zone                      | Modal creates all three attack types; the type-specific field shown matches the selected type (phantom count / coordinate vector / falsification magnitude), one at a time |
| Delete zone                            | Jamming and spoofing counts went 1 to 2 to 1 with backend and 3D scene tracking in step                                                                                    |
| Start / Stop / Reset                   | Buttons enable and disable correctly; agents move; minimap appears; reset restores start state                                                                             |
| Live readouts                          | Protocol stats, attack metrics, run summary, agent list, LLM context and V2V LOS/NLOS all update during a run                                                              |
| Results modal                          | Appears on stop with charts and PNG/JSON/CSV export                                                                                                                        |
| Chat Control (AC-U7)                   | "list tools" executed `list_tools({})` and rendered the tool catalogue; still the operator MCP surface in Ep1                                                              |

## Investigated and found not to be defects

Recorded because they look like bugs from a screenshot alone:

- **`TP / FP / FN / TN` display `idle` before a run.** Intended empty state (`count()` in
  `updateAttackMetricsPanel`), not a corrupted value.
- **Chat input reports `disabled` mid-send.** The send handler disables the field while awaiting the
  model and re-enables it on completion. Sampling the DOM during that window suggests a dead input;
  the element carries no `disabled` or `readonly` attribute.
- **LOS/NLOS counters "not hiding" for legacy comm.** They do hide; the poll only un-hides them when
  `v2v_channel` is selected.
