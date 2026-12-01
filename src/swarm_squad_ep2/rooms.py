"""Room events for The Digital Dialogue.

One synthesizer turns simulator state into the event stream the rooms render. It runs inside
the simulation process, where the plane's trails and the agent states live, and is read two
ways: pushed over ``/ws/rooms`` and pulled from ``/rooms/events?since=``. Both carry the same
records, so the browser has one ingest path whichever transport is up.

Each event names its rooms implicitly through its ``kind``. Channels are participant-first
(Swarm, one per vehicle, one per reasoning agent); a kind lands in one room of one or more channels:

    telemetry  -> Vehicle N #telemetry          (I1: position, speed, link quality)
    link       -> Vehicle N #neighbours         (pairwise link state from the controller)
    proposal   -> LLM N #proposals, Swarm #reasoning-plane   (I3 own / I2 peer, R3 render)
    peer_rx    -> LLM N #peers                  (what N actually heard, and from whom)
    decision   -> LLM N #gate, Vehicle N #my-llm, Swarm #gate-audit   (I5)
    digest     -> Vehicle N #my-llm             (I1: what the reasoner was shown)
    supervisor -> Swarm #supervisor             (Ep1 central LLM guidance)

Every kind is keyed on *state*, not time: a stable link, an unchanged record, a parked vehicle
each say so once. Nothing here writes to the simulation. It only reads.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Iterable

from swarm_squad_ep2.render import describe_record

RING = 2000
LINK_BUCKET = 0.05  # link quality is re-announced when it crosses a 5 % step


class RoomEventSource:
    """Ring buffer of room events with monotonically increasing ``seq``.

    ``collect()`` is idempotent per state: it keys telemetry on the vehicle's state and the
    plane trails on their round, so calling it every 250 ms emits each fact once.
    """

    def __init__(self, ring: int = RING) -> None:
        self._events: deque = deque(maxlen=ring)
        self._seq = 0
        self._seen: set[str] = set()
        self._telemetry_state: dict[str, tuple] = {}
        self._link_state: dict[tuple, str] = {}
        self._rx_state: dict[tuple, str] = {}

    # ---- reading -----------------------------------------------------------
    @property
    def seq(self) -> int:
        return self._seq

    def events_since(self, since: int, limit: int = 500) -> list[dict]:
        out = [e for e in self._events if e["seq"] > since]
        return out[-limit:]

    def reset(self) -> None:
        self._events.clear()
        self._seen.clear()
        self._telemetry_state.clear()
        self._link_state.clear()
        self._rx_state.clear()

    # ---- writing -----------------------------------------------------------
    def _emit(self, key: str, event: dict) -> bool:
        if key in self._seen:
            return False
        self._seen.add(key)
        if len(self._seen) > 4 * RING:
            self._seen.clear()
        self._seq += 1
        event["seq"] = self._seq
        event.setdefault("ts", time.time())
        self._events.append(event)
        return True

    def _emit_on_change(
        self, store: dict, ident: tuple, state: str, event: dict
    ) -> bool:
        """Emit when ``state`` differs from the last one recorded for ``ident``.

        Unlike ``_emit``'s seen-set this lets a state recur: a link that degrades and then
        recovers announces the recovery.
        """
        if store.get(ident) == state:
            return False
        store[ident] = state
        self._seq += 1
        event["seq"] = self._seq
        event.setdefault("ts", time.time())
        self._events.append(event)
        return True

    def collect(
        self,
        agents: dict[str, Any],
        plane=None,
        supervisor_guidance: Iterable[dict] = (),
        mode: str = "central",
        controller=None,
    ) -> int:
        """Pull everything new out of the simulator state. Returns how many events were added."""
        added = 0
        now = time.time()
        vehicles = {
            agent_id: agent
            for agent_id, agent in agents.items()
            if not getattr(agent, "is_phantom", False)
        }

        for agent_id, agent in agents.items():
            if getattr(agent, "is_phantom", False):
                continue
            position = [float(p) for p in agent.position]
            speed = float(sum(v * v for v in agent.velocity) ** 0.5)
            link = float(agent.communication_quality)
            jammed = bool(agent.jammed)
            state = (
                round(position[0], 1),
                round(position[1], 1),
                round(speed, 1),
                round(link, 2),
                jammed,
            )
            if self._telemetry_state.get(agent_id) == state:
                continue
            self._telemetry_state[agent_id] = state
            added += self._emit(
                f"tel|{agent_id}|{state}",
                {
                    "kind": "telemetry",
                    "agent_id": agent_id,
                    "position": position,
                    "speed": speed,
                    "link_quality": link,
                    "jammed": jammed,
                    "ts": now,
                },
            )

        added += self._collect_links(controller, vehicles, now)

        if plane is not None and mode == "distributed":
            added += self._collect_peer_rx(plane, vehicles, now)
            # Spread the trail entry first: a record carries its own ``kind`` ("own"/"peer")
            # and its wire ``seq``, and the event's kind and seq must win.
            for record in list(getattr(plane, "record_trail", ())):
                added += self._emit(
                    f"prop|{record.get('src')}|{record.get('round')}|{record.get('kind')}",
                    {
                        **record,
                        "record_kind": record.get("kind"),
                        "kind": "proposal",
                        "ts": now,
                    },
                )
            for entry in list(getattr(plane, "audit_trail", ())):
                added += self._emit(
                    f"dec|{entry.get('agent_id')}|{entry.get('round')}",
                    {**entry, "kind": "decision", "ts": now},
                )
            for agent_id, digest in dict(getattr(plane, "digest_trail", {})).items():
                added += self._emit(
                    f"dig|{agent_id}|{digest.get('round')}",
                    {**digest, "kind": "digest", "agent_id": agent_id, "ts": now},
                )
        elif mode == "central":
            for guidance in supervisor_guidance:
                agent_id = guidance.get("agent_id")
                stamp = guidance.get("timestamp") or ""
                added += self._emit(
                    f"sup|{agent_id}|{stamp}",
                    {
                        "kind": "supervisor",
                        "agent_id": agent_id,
                        "reasoning": guidance.get("reasoning", ""),
                        "direction": guidance.get("direction"),
                        "speed": guidance.get("speed"),
                        "ts": now,
                    },
                )
        return added

    # ---- vehicle <-> neighbour link state -----------------------------------
    def _collect_links(self, controller, vehicles: dict[str, Any], now: float) -> int:
        """One ``link`` event per pair per *change* of link state.

        The MAVLink bus is broadcast with per-sender loss, so there is no per-pair delivery to
        report; what a vehicle's neighbourhood actually consists of is the controller's link
        matrix (quality phi_ij, LOS/NLOS, distance, above or below the PT threshold). That is
        what the formation term acts on, so that is what the room shows.
        """
        getter = getattr(controller, "get_communication_links", None)
        if not callable(getter):
            return 0
        try:
            links = getter()
        except (
            Exception
        ):  # pragma: no cover - visualization must never break the stream
            return 0
        added = 0
        for link in links:
            a, b = link.get("from"), link.get("to")
            if a not in vehicles or b not in vehicles:
                continue
            quality = float(link.get("quality", 0.0))
            bucket = round(quality / LINK_BUCKET) * LINK_BUCKET
            strong = bool(link.get("strong", False))
            link_type = link.get("link_type") or "n/a"
            jammed = bool(getattr(vehicles[a], "jammed", False)) or bool(
                getattr(vehicles[b], "jammed", False)
            )
            state = f"{bucket:.2f}|{strong}|{link_type}|{jammed}"
            added += self._emit_on_change(
                self._link_state,
                (a, b),
                state,
                {
                    "kind": "link",
                    "from": a,
                    "to": b,
                    "quality": round(quality, 3),
                    "distance": round(float(link.get("distance", 0.0)), 1),
                    "strong": strong,
                    "link_type": link_type,
                    "snr_db": link.get("snr_db"),
                    "jammed": jammed,
                    "ts": now,
                },
            )
        return added

    # ---- reasoning agent <-> peers --------------------------------------------
    def _collect_peer_rx(self, plane, vehicles: dict[str, Any], now: float) -> int:
        """What each reasoning agent heard this round, keyed on change.

        ``plane.last_inbox`` is the per-receiver inbox after per-link delivery. A record that
        arrives unchanged round after round is announced once; a peer that goes quiet (its
        record dropped on the jammed link) is announced once as ``heard=False``.
        """
        inbox = getattr(plane, "last_inbox", None)
        if not inbox:
            return 0
        ids = [a for a in getattr(plane, "ids", []) if a in vehicles]
        idx = getattr(plane, "idx", {})
        by_src = {idx[a]: a for a in ids if a in idx}
        byz = set(getattr(plane, "byz", ()))
        round_k = int(getattr(plane, "round_k", 0))
        added = 0
        for receiver in ids:
            heard: dict[str, dict] = {}
            for rec in inbox.get(receiver, []):
                sender = by_src.get(rec.get("src"))
                if sender is not None and sender not in heard:
                    heard[sender] = rec
            for sender in ids:
                if sender == receiver:
                    continue
                rec = heard.get(sender)
                if rec is None:
                    added += self._emit_on_change(
                        self._rx_state,
                        (receiver, sender),
                        "silent",
                        {
                            "kind": "peer_rx",
                            "receiver": receiver,
                            "sender": sender,
                            "heard": False,
                            "byzantine": sender in byz,
                            "round": round_k,
                            "ts": now,
                        },
                    )
                    continue
                described = describe_record(rec, sender)
                state = (
                    described["intent"],
                    described["req_auth"],
                    round(float(described["bearing_deg"] or 0.0) / 10.0) * 10.0,
                    described["speed_frac"],
                    described["alt_band"],
                )
                added += self._emit_on_change(
                    self._rx_state,
                    (receiver, sender),
                    str(state),
                    {
                        **described,
                        "kind": "peer_rx",
                        "receiver": receiver,
                        "sender": sender,
                        "heard": True,
                        "byzantine": sender in byz,
                        "round": round_k,
                        "ts": now,
                    },
                )
        return added


_source: RoomEventSource | None = None


def get_room_source() -> RoomEventSource:
    global _source
    if _source is None:
        _source = RoomEventSource()
    return _source
