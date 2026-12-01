# ADR 005 - Channels are participant-first; a Channel is one participant's set of Rooms

- Status: accepted
- Date: 2026-09-03
- Supersedes: the room grouping in ADR 004 (SWARM / VEHICLE / LLM / VEH2LLM as flat kinds). ADR
  004's other decisions stand: three tabs, one event synthesizer with two transports, Ep1 engine
  reused by id, telemetry keyed on state.

## Context

ADR 004 grouped rooms by _kind_: all vehicle rooms, then all LLM rooms, then all pairs. At seven
vehicles that was 23 rooms in one list; the user's request added two more kinds ("a vehicle with its
neighbours", "an LLM with its neighbours"), which would have made it 37. A flat list of 37 rooms
answers "show me every room" and nothing else. The question a researcher asks is "show me Vehicle 3":
its telemetry, who it can hear, what its reasoner did.

## Decision

The dialogue is organised like a Discord server: a far-left rail of **participants** (the Swarm,
then each Vehicle, then each LLM in distributed mode), and a room list that shows only the selected
participant's rooms. Vocabulary, recorded in `CONTEXT.md`:

- **Channel**: one participant's set of rooms. Selecting a participant selects its channel.
- **Room**: one message stream inside a channel. Unchanged from ADR 003/004.

| channel   | rooms                                                                                               |
| --------- | --------------------------------------------------------------------------------------------------- |
| Swarm     | `#operator` (writable), `#reasoning-plane` and `#gate-audit` (distributed), `#supervisor` (central) |
| Vehicle N | `#telemetry`, `#neighbours`, `#my-llm`                                                              |
| LLM N     | `#proposals`, `#peers`, `#gate`                                                                     |

**Neighbour is measured, not assumed.** For a vehicle, `#neighbours` shows the controller's link
matrix: quality φᵢⱼ, LOS/NLOS, distance, above or below the `PT` threshold, one line per _change_.
For a reasoning agent, `#peers` shows the records that actually landed in its inbox this round and
which peers went silent. Both come from state the simulator already computes; neither invents a
per-pair MAVLink delivery the bus does not model (rejected below).

**The members panel is presence.** For a vehicle channel it lists the other vehicles ranked by
link quality with a reliable/degraded/jammed dot; for an LLM channel the other reasoners with
heard/silent and live-model/doctrine/Byzantine; for the Swarm, everyone.

**Unread is quiet; alerts are loud.** A participant with unseen messages shows Discord's small pill.
A red count is reserved for transitions the operator should notice: a vehicle becoming jammed, a
link degrading, a gate decision turning into BRAKE, a peer going silent, a Byzantine sender's first
record. A 200-round brake streak is one alert, not 200.

## Rejected

- **Kind-first with two more groups.** 37 rooms in one list; the thing being asked for (one
  participant's story) is spread over five groups.
- **Per-receiver MAVLink delivery so `#neighbours` could show real message receipt.** Truthful,
  but it changes Ep1 physics and the protocol counters, and the plane reads
  `bus.get_perceived_positions` swarm-wide, so Stage 6 reproduction is at risk. That is a research
  decision for a future ADR, not a UI one. Link state is what the formation term acts on anyway.
- **Counts on every participant.** Telemetry makes every vehicle "99+" within a minute; the badge
  carries no information.

## Consequences

- Room ids are `vehicle:<agent>:<room>` and `llm:<agent>:<room>`; `Ep2.selectChannel` keeps the ADR
  004 ids working as aliases.
- Two new event kinds, `link` and `peer_rx`, both keyed on state change (a recovered link is
  re-announced; a `seen` set would have swallowed it).
- `DistributedReasoningPlane` gains one attribute, `last_inbox`, so the dashboard can read who heard
  whom. It is an assignment of an existing local, not a behaviour change.
