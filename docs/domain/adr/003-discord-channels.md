# ADR 003 — Channel-based UI for the reasoning plane, operator input confined to one room

- Status: accepted; channel taxonomy and placement **superseded by ADR 004**. The two rules below
  (operator-only input; renders, not prose) stand unchanged.
- Date: 2026-09-03

## Context

Ep1's GUI has a single "Chat Control" box: the operator types natural language and an MCP-style tool
loop moves agents or adds zones. With one supervisory LLM that is sufficient — there is one
conversation.

Distributed mode has many concurrent conversations: N reasoning agents each producing a proposal per
round, peer records crossing a jammed reasoning plane, a gate deciding admit or reject per vehicle
per step, and an operator who can still intervene. A single scrolling box cannot show that, and the
interesting behaviour (whether a quorum formed, why a command was braked, which peer got suspected)
is invisible without it.

## Decision

The Ep2 GUI replaces the single chat box with a Discord-style server/channel sidebar plus a message
pane. Channels map onto the architecture's interfaces rather than being invented:

| Channel            | Contents                                                                                    | Interface      |
| ------------------ | ------------------------------------------------------------------------------------------- | -------------- |
| `#operator`        | Today's MCP chat: move agent, add zone, …                                                   | L4             |
| `#supervisor`      | Central LLM guidance and parse stats. Hidden in distributed mode                            | Ep1 controller |
| `#reasoning-plane` | R3 English renders of the packed peer records                                               | I2             |
| `#gate-audit`      | Admitted or rejected, granted `a*`, reason code, proposal ids                               | I5             |
| `#vehicle-N`       | That vehicle's L3↔L2 and L2↔L1 traffic: digest in, admitted command out, fallback notices | I1, I3, I4     |

Two rules:

1. **The operator can type only in `#operator`.** Every other channel is a read-only view of machine
   traffic. Letting a human type into `#reasoning-plane` would fabricate a proposal from a source
   that never sent one, which breaks the audit log's meaning and INV4's premise that trust is
   computed from observed behaviour.
2. **`#reasoning-plane` shows renders, not free text.** The wire format has no string field at all;
   R3 is reconstructed at the operator interface from the codebook. The channel must not create the
   impression that vehicles exchange prose — that is precisely the injection channel the schema
   exists to remove.

Ep1's GUI is left alone. Its Chat Control keeps working; the channel UI ships only in Ep2.

## Rejected alternatives

- **Visualisation-only channels with the old chat box kept separately.** Two input surfaces for one
  operator, and the box would duplicate `#operator`.
- **Per-agent DMs as the primary structure.** Vehicle-to-LLM pairs are visible, but the peer plane
  and the gate — where the Byzantine story actually happens — get no home.
- **Adding channels to Ep1's GUI.** Ep1 is a released teaching artefact; its panel should keep
  matching its documentation and assignments.

## Consequences

- Every channel is backed by an existing interface, so "what should this room show?" has an answer
  from the architecture rather than from taste.
- The gate becomes observable, which is what makes braking and rare A3 quorums legible instead of
  looking like malfunctions.
- The Byzantine control (a research toggle, off by default) has a natural home: its effects surface in
  `#reasoning-plane` and `#gate-audit`.
- New per-vehicle channels appear and disappear with swarm size, so the sidebar must be built from
  live agent state rather than hardcoded.
