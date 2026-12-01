# ADR 004 — The Digital Dialogue: three tabs, entity-grouped rooms, one event stream

- Status: accepted; the room grouping (SWARM / VEHICLE / LLM / VEH2LLM) is superseded by
  [ADR 005](005-participant-first-channels.md), which makes channels participant-first. The three
  tabs, the single event synthesizer, the two transports and the reuse of Ep1 by id stand.
- Date: 2026-09-03
- Supersedes: the channel taxonomy and placement in ADR 003. ADR 003's two rules — the operator
  types only in `#operator`, and machine rooms show codebook renders, never prose — are unchanged.

## Context

ADR 003 put the rooms in the right-hand column of the Ep1-style dashboard, beneath six collapsible
panels, and grouped them by architecture interface (`#operator`, `#reasoning-plane`, `#gate-audit`,
`#vehicle-N`). Three things did not survive contact with use:

1. **The column was unusable.** 68 KB of markup copied from Ep1, six panels plus the rooms in
   380 px. Read-only readouts and the knobs that decide a run competed for the same space.
2. **The rooms were the wrong shape for the question being asked.** The user's reference design
   groups conversation by _participant_ — vehicles, LLMs, and each vehicle-to-LLM pair — because
   the thing to see in a double multi-agent system is who is talking to whom. Interface-named rooms
   answer "what crossed I2?"; participant rooms answer "what did LLM 3 tell Vehicle 3, and what did
   the gate do about it?". The second is what the research is about.
3. **Three polling endpoints with client-side dedupe sets.** Each room re-derived its own events
   in the browser, so the socket the reference design shows ("WebSocket: Connected") had nowhere to
   plug in without a fourth copy of that logic.

Two measured performance causes were fixed alongside (`VOXEL_SIZE` ignored and hardcoded to a
4,000,000-voxel grid; `dt=0.1` in the live loop against `dt=0.5` everywhere else). They are
recorded in `tests/test_simulation_performance.py`, not here.

## Decision

**Three tabs.** SIMULATION keeps the 3D scene and a rail containing only what decides the next run
(reasoning mode, formation, path, comm model, crypto, LLM, speed, Start/Stop/Reset) plus a threat
authoring drawer. DIALOGUE is the full-width room UI. ANALYSIS holds every read-only readout.

**Rooms grouped by participant, with a SWARM group for the interfaces that have no single owner.**

| group   | rooms                                                                                    | interface                  |
| ------- | ---------------------------------------------------------------------------------------- | -------------------------- |
| SWARM   | `#operator`, `#supervisor` (central), `#reasoning-plane` and `#gate-audit` (distributed) | L4, Ep1 controller, I2, I5 |
| VEHICLE | one per vehicle                                                                          | I1                         |
| LLM     | one per vehicle, distributed only                                                        | I3                         |
| VEH2LLM | one per vehicle, distributed only                                                        | I1 → I3 → I5 → I4          |

A room's content is still defined by an interface, so "what should this room show?" keeps an answer
from the architecture rather than from taste. The Users panel lists a room's participants.

**One event synthesizer, two transports.** `RoomEventSource` runs in the simulation process, reads
the plane's trails and the agent states, and emits each fact once with a monotonic `seq`. The
simulation service exposes it as `GET /rooms/events?since=` and `WS /ws/rooms`; the dashboard
relays the socket and proxies the pull. The browser has a single ingest path and a cursor, so the
socket dropping degrades to polling with no duplicated or missing messages.

**The Ep1 engine is reused by id, not copied.** `app.js` binds every control to an element id, so
the tab redesign is a DOM reorganization: every id from Ep1's page is present exactly once in Ep2's
(pinned by `test_ep2_shell_keeps_every_id_ep1_binds`), and the shell markup is written fresh. Ep1's
mirroring of LLM guidance into the chat box is switched off in Ep2, because that traffic now has its
own rooms and `#operator` is the command console.

**Telemetry is keyed on state, not time.** A parked vehicle posts once; a moving one keeps talking.

**The reference's battery slot carries link quality.** The simulator has no battery model, and the
rooms show measured quantities only.

## Rejected

- **Interface-named rooms restyled to look like the reference.** Keeps the wrong shape.
- **Participant rooms only, folding the gate into each pair room.** Loses the swarm-level view of the
  peer bus and of quorum formation, which is the Byzantine story.
- **Two tabs, Analysis merged into Simulation.** Puts the clutter back.
- **Polling only.** Works, but leaves the transport the reference shows unimplemented and keeps three
  synthesizers alive.

## Consequences

- Rooms appear and disappear with swarm size and mode; the sidebar is built from live state.
- In central mode the LLM and VEH2LLM groups are absent by construction, which is itself a useful
  visual of what "one supervisor" means.
- The socket makes the dashboard sensitive to the simulation process being restarted; the
  indicator says "reconnecting" and polling takes over, then the socket returns.
- Ep1's own dashboard is untouched beyond the performance fix it inherits.
