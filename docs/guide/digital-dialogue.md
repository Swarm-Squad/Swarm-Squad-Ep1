# The Ep2 dashboard: Surviving The Jam, The Digital Dialogue, The Debrief

`uv run swarm-squad-ep2`, then `http://localhost:5000`. Three tabs; the header carries the mode
chip, the transport chip (Live over WebSocket, or Polling), the service health group, and the
light/dark toggle. The page title and the subtitle under "Swarm Squad" follow the tab you are on.

Vocabulary used below is defined in [`../domain/CONTEXT.md`](../domain/CONTEXT.md); the decisions
behind the layout are [ADR 004](../domain/adr/004-digital-dialogue.md) and
[ADR 005](../domain/adr/005-participant-first-channels.md).

## Simulation: Surviving The Jam

The 3D scene plus a rail of four sections. Open state is remembered between visits.

| section       | controls                                                                                                                                                                                                                                                                                                   |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Run**       | Formation, path algorithm, comm model (with LOS/NLOS counts), and the active-runtime readout. Applied immediately, running or not.                                                                                                                                                                         |
| **Threats**   | Jamming/obstacle zones and spoofing zones (add, select, delete), then message authentication: on/off, HMAC-SHA256 / ChaCha20-Poly1305 / AES-256-CTR, with verified/rejected counters once traffic flows.                                                                                                   |
| **Reasoning** | LLM assistance (master switch). Mode: **Central** is Ep1's one supervisor, advice blended; **Distributed** is one reasoning agent per vehicle, proposals admitted through the gate. Distributed adds: live LLM per vehicle, the **separation clause**, and the Byzantine agent (research; off by default). |
| **Playback**  | Speed presets, `0.5x` to `max`. Wall-clock pacing only; the integration step is the same at every setting.                                                                                                                                                                                                 |

Start, Stop and Reset are pinned at the bottom. The mode you select is installed when you press
**Start**, because the loop binds its reasoning controller at entry.

**Separation clause.** `worstcase` (default) is the sound clause from Stage 6 §6.4: it inflates the
separation floor by `v_max·dt`, which at 7 vehicles means a converged formation brake-locks at the
destination and the run does not end on its own. `static` is the Stage 4 clause: unsound in
principle, and the run completes. `reported` uses the neighbour's own reported speed. This is a
research trade-off exposed as a knob, not a bug to pick a side on.

## Dialogue: The Digital Dialogue

Organised like a chat server. The far-left rail lists **participants**: the Swarm, then each
Vehicle, then (in distributed mode) each LLM. Click one to open its **channel**; the room list shows
that participant's rooms; the panel on the right lists its members with presence.

| channel   | room                               | what appears                                                                                                                                           |
| --------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Swarm     | `#operator`                        | the MCP command chat. **The only room that accepts input.**                                                                                            |
|           | `#supervisor` _(central)_          | the central LLM's guidance                                                                                                                             |
|           | `#reasoning-plane` _(distributed)_ | peer records as they cross the air, rendered from the codebook (I2)                                                                                    |
|           | `#gate-audit` _(distributed)_      | one line per admission decision: level, quorum, admitted `u` (I5)                                                                                      |
| Vehicle N | `#telemetry`                       | position, speed, link quality, jammed (I1); a parked vehicle says so once                                                                              |
|           | `#neighbours`                      | this vehicle's link to each other vehicle: quality, LOS/NLOS, distance, reliable or degraded. One line per change, recoveries included                 |
|           | `#my-llm`                          | this vehicle and its reasoning agent: the digest it sent, the gate's decision, the admitted command; a `band hold` badge when altitude was handed back |
| LLM N     | `#proposals`                       | its own record each round (I3), live model or doctrine                                                                                                 |
|           | `#peers`                           | the records it actually received, by sender, and which peers went silent                                                                               |
|           | `#gate`                            | what the gate did with its proposals                                                                                                                   |

**Members.** For a vehicle channel: the other vehicles ranked by link quality, with a dot for
reliable (link at or above `PT`), degraded, or jammed. For an LLM channel: the other reasoners,
heard or silent this round, live model or doctrine, and a `byz` badge on a compromised one. For the
Swarm: everyone.

**Unread and alerts.** A participant with unseen messages shows a small pill beside its avatar. A
red count is an alert: a vehicle became jammed, a link degraded, a decision turned into BRAKE, a
peer went silent, or a Byzantine sender's first record arrived. Alerts count transitions, so a long
brake streak is one alert.

Messages group by author like a chat client: avatar and name once, then continuation lines with the
time on hover. Vehicle avatars carry that vehicle's colour, the same colour it has in the 3D scene
and in the Debrief charts; LLM avatars are the same colour with a dashed ring.

Machine rooms are read-only on purpose: a human typing into `#reasoning-plane` would fabricate a
proposal from a source that never sent one. Nothing you read there was ever prose on the air; the
wire carries a 9-byte record and the sentence is reconstructed from the codebook at your screen.

## Debrief: The Debrief

A KPI strip (progress to destination, steps, mean link, dominant authority level, records delivered
and dropped, envelope violations, band holds), four live charts (distance to destination, link
quality with the jammed count, authority mix per round, records on the air), and the tables: the
vehicles (with colour swatch, state, position, speed, link, remove), MAVLink protocol counters, the
reasoning plane summary, spoof detection with its confusion matrix and run summary, and the LLM
activity panel. "Open run results" opens the results modal with the Jn/rn charts and PNG/JSON/CSV
export.

## Keeping it running

`uv run swarm-squad-ep2 services --detach` starts both services in their own sessions, logs to
`.swarm-squad/`, and records their pids; `swarm-squad-ep2 status` and `swarm-squad-ep2 stop` manage
them from any later shell. See [`runtime-and-cli.md`](runtime-and-cli.md).

## Reading a distributed run

- **A0 controller** most of the time is normal: the gate admitted the inherited controller.
- **A2 own** means a vehicle's own proposal was admitted.
- **A3 quorum** means at least `2F+1` mutually consistent peer records agreed. It is an exception
  path; a few percent is expected under a single jamming zone.
- **BRAKE** concentrates near the destination, where the inflated separation margin binds. It is an
  authority level, not an error. Switch the separation clause if you want the run to end on its own.
- A `byzantine` tag marks records from the vehicle you compromised. The point of the exercise is
  that they change nothing about safety: envelope violations stay at 0.

Every number above is defined, and its limits stated, in [`../research/README.md`](../research/README.md).
