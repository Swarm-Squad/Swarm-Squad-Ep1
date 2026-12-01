"""The Digital Dialogue's event stream: one synthesizer, two transports."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from swarm_squad_ep1.algo import llm_controller as ep1_llm
from swarm_squad_ep2.rooms import RoomEventSource


def _agent(
    agent_id: str, pos=(0.0, 0.0, 2.0), speed=(0.0, 0.0, 0.0), link=1.0, jammed=False
):
    return SimpleNamespace(
        agent_id=agent_id,
        position=list(pos),
        velocity=list(speed),
        communication_quality=link,
        jammed=jammed,
        is_phantom=agent_id.startswith("phantom_"),
    )


def test_telemetry_is_keyed_on_state_not_time():
    """A parked vehicle says so once; a moving one keeps talking."""
    source = RoomEventSource()
    agents = {"agent1": _agent("agent1")}

    assert source.collect(agents) == 1
    assert source.collect(agents) == 0  # nothing changed

    agents["agent1"].position = [3.0, 0.0, 2.0]
    assert source.collect(agents) == 1
    assert [e["kind"] for e in source.events_since(0)] == ["telemetry", "telemetry"]


def test_phantoms_never_get_a_room():
    source = RoomEventSource()
    source.collect(
        {"agent1": _agent("agent1"), "phantom_zone_1_1": _agent("phantom_zone_1_1")}
    )
    assert {e["agent_id"] for e in source.events_since(0)} == {"agent1"}


def test_plane_trails_become_room_events_with_the_event_kind_winning():
    """A record carries kind='own' and a wire seq; the event's kind and seq must win."""
    plane = SimpleNamespace(
        record_trail=deque(
            [
                {
                    "src": 0,
                    "sender": "agent1",
                    "seq": 17,
                    "kind": "own",
                    "round": 3,
                    "render": "agent1 (...)",
                    "intent": "hold",
                }
            ]
        ),
        audit_trail=deque(
            [
                {
                    "agent_id": "agent1",
                    "round": 3,
                    "level": "A2",
                    "quorum": 0,
                    "peers_offered": 0,
                    "command": [0, 0.5, 0],
                }
            ]
        ),
        digest_trail={
            "agent1": {
                "round": 3,
                "sev": 0.1,
                "linkq": 0.9,
                "neighbours": 2,
                "records_received": 2,
            }
        },
    )
    source = RoomEventSource()
    source.collect({}, plane=plane, mode="distributed")

    kinds = {e["kind"] for e in source.events_since(0)}
    assert kinds == {"proposal", "decision", "digest"}
    proposal = next(e for e in source.events_since(0) if e["kind"] == "proposal")
    assert proposal["record_kind"] == "own"
    assert proposal["seq"] != 17, "the event cursor must not be the record's wire seq"

    # Idempotent: the same trails add nothing the second time.
    assert source.collect({}, plane=plane, mode="distributed") == 0


def test_supervisor_guidance_only_in_central_mode():
    guidance = [
        {
            "agent_id": "agent2",
            "reasoning": "veer right",
            "timestamp": "t1",
            "direction": [1, 0, 0],
            "speed": 0.5,
        }
    ]
    source = RoomEventSource()
    source.collect({}, supervisor_guidance=guidance, mode="distributed")
    assert source.events_since(0) == []
    source.collect({}, supervisor_guidance=guidance, mode="central")
    assert [e["kind"] for e in source.events_since(0)] == ["supervisor"]


def test_link_events_are_keyed_on_change_and_recover():
    """Vehicle N #neighbours: one line per change of a pair's link state, recovery included."""
    links = [
        {
            "from": "agent1",
            "to": "agent2",
            "quality": 0.98,
            "distance": 4.2,
            "strong": True,
            "link_type": "LOS",
        },
        {
            "from": "agent1",
            "to": "phantom_1",
            "quality": 0.9,
            "distance": 1.0,
            "strong": True,
        },
    ]
    controller = SimpleNamespace(get_communication_links=lambda: links)
    agents = {
        "agent1": _agent("agent1"),
        "agent2": _agent("agent2", pos=(4.0, 0.0, 2.0)),
        "phantom_1": _agent("phantom_1"),
    }
    source = RoomEventSource()
    source.collect(agents, controller=controller)
    link_events = [e for e in source.events_since(0) if e["kind"] == "link"]
    assert [(e["from"], e["to"]) for e in link_events] == [
        ("agent1", "agent2")
    ]  # no phantoms
    assert link_events[0]["link_type"] == "LOS" and link_events[0]["strong"] is True

    # Same state, jitter inside the 5 % bucket: nothing new.
    links[0]["quality"] = 0.99
    assert source.collect(agents, controller=controller) == 0

    # Degrades to NLOS below threshold: announced once...
    links[0].update(quality=0.61, strong=False, link_type="NLOS")
    assert source.collect(agents, controller=controller) == 1
    assert source.collect(agents, controller=controller) == 0
    # ...and the recovery is announced too, which a seen-set would have swallowed.
    links[0].update(quality=0.98, strong=True, link_type="LOS")
    assert source.collect(agents, controller=controller) == 1
    kinds = [e["strong"] for e in source.events_since(0) if e["kind"] == "link"]
    assert kinds == [True, False, True]


def test_peer_rx_reports_what_each_reasoner_heard():
    """LLM N #peers: per receiver, who was heard (with the record) and who went silent."""
    from swarm_squad_ep2.plane.swarm_bridge import make_record

    ids = ["agent1", "agent2", "agent3"]
    rec2 = make_record(1, 4, "maintain_formation", 1.0, 0.5, 2, 0.0, 1.0, 1, "clear")
    plane = SimpleNamespace(
        ids=ids,
        idx={a: i for i, a in enumerate(ids)},
        byz={"agent3"},
        round_k=4,
        record_trail=deque(),
        audit_trail=deque(),
        digest_trail={},
        # agent1 heard agent2 only; agent3's record was dropped on the link.
        last_inbox={"agent1": [rec2], "agent2": [], "agent3": []},
    )
    agents = {a: _agent(a) for a in ids}
    source = RoomEventSource()
    source.collect(agents, plane=plane, mode="distributed")
    rx = [
        e
        for e in source.events_since(0)
        if e["kind"] == "peer_rx" and e["receiver"] == "agent1"
    ]
    by_sender = {e["sender"]: e for e in rx}
    assert by_sender["agent2"]["heard"] is True
    assert by_sender["agent2"]["intent"] == "maintain_formation"
    assert "agent2" in by_sender["agent2"]["render"]
    assert (
        by_sender["agent3"]["heard"] is False
        and by_sender["agent3"]["byzantine"] is True
    )

    # Unchanged inbox next round: silence.
    plane.round_k = 5
    assert source.collect(agents, plane=plane, mode="distributed") == 0
    # agent3's record arrives: one new line for that pair only.
    rec3 = make_record(2, 5, "egress_bearing", 2.0, 0.6, 2, 0.5, 0.5, 3, "jam_egress")
    plane.last_inbox["agent1"].append(rec3)
    assert source.collect(agents, plane=plane, mode="distributed") == 1
    # Central mode never produces peer traffic.
    assert source.collect(agents, plane=plane, mode="central") == 0


def test_events_since_is_a_cursor():
    source = RoomEventSource()
    agents = {f"agent{i}": _agent(f"agent{i}", pos=(i, 0, 2)) for i in range(1, 4)}
    source.collect(agents)
    all_events = source.events_since(0)
    assert [e["seq"] for e in all_events] == [1, 2, 3]
    assert [e["seq"] for e in source.events_since(2)] == [3]
    assert source.events_since(3) == []


# ---------------------------------------------------------------------------
# Transports on the simulation service
# ---------------------------------------------------------------------------


@pytest.fixture
def sim_rooms_client():
    import swarm_squad_ep2.sim_api as ep2_sim
    from swarm_squad_ep2.rooms import get_room_source

    get_room_source().reset()
    with TestClient(ep2_sim.app) as client:
        client.post("/simulation/reasoning_mode", json={"mode": "central"})
        yield client
        client.post("/simulation/reasoning_mode", json={"mode": "central"})
        ep1_llm.reset_llm_controller()
        get_room_source().reset()


@pytest.mark.api
def test_pull_transport_returns_telemetry_for_every_real_vehicle(sim_rooms_client):
    data = sim_rooms_client.get("/rooms/events?since=0").json()
    real = [
        a
        for a in sim_rooms_client.get("/agents").json()["agents"]
        if not a.startswith("phantom_")
    ]

    telemetry = [e for e in data["events"] if e["kind"] == "telemetry"]
    assert {e["agent_id"] for e in telemetry} == set(real)
    assert data["seq"] >= len(real)
    assert data["status"]["mode"] == "central"

    # Cursor semantics: nothing new when nothing moved.
    again = sim_rooms_client.get(f"/rooms/events?since={data['seq']}").json()
    assert again["events"] == []


@pytest.mark.api
def test_push_transport_streams_frames(sim_rooms_client):
    import swarm_squad_ep1.simulation.api as sim

    with sim_rooms_client.websocket_connect("/ws/rooms") as socket:
        # Move a vehicle so a fresh event exists after the socket opened.
        agent = next(iter(sim.agent_states.values()))
        agent.position = [agent.position[0] + 5.0, agent.position[1], agent.position[2]]
        frame = socket.receive_json()
        assert "events" in frame and "status" in frame and "seq" in frame
        kinds = {e["kind"] for e in frame["events"]}
        assert "telemetry" in kinds
        assert frame["status"]["mode"] == "central"


@pytest.mark.api
def test_distributed_mode_streams_plane_events(sim_rooms_client):
    sim_rooms_client.post(
        "/simulation/reasoning_mode",
        json={"mode": "distributed", "use_live_llm": False},
    )
    from swarm_squad_ep2.reasoning import get_reasoning_manager

    manager = get_reasoning_manager()
    assert manager.plane is not None
    import swarm_squad_ep1.simulation.api as sim

    # One reasoning round and one gate decision per vehicle, the way the loop would drive it.
    active = manager.plane.check_agents_needing_assistance(sim.agent_states)
    for agent_id in active:
        manager.plane.apply_guidance(
            agent_id, [0.0, 0.5, 0.0], manager.plane.get_guidance(agent_id), 1.0
        )

    data = sim_rooms_client.get("/rooms/events?since=0").json()
    kinds = {e["kind"] for e in data["events"]}
    assert {"proposal", "decision", "digest"} <= kinds
    own = [
        e
        for e in data["events"]
        if e["kind"] == "proposal" and e["record_kind"] == "own"
    ]
    assert own and all("render" in e for e in own)


# ---------------------------------------------------------------------------
# GUI relay
# ---------------------------------------------------------------------------


def test_gui_pull_proxy_degrades_when_the_simulation_is_down(monkeypatch):
    import swarm_squad_ep1.chat.app as ep1_chat
    import swarm_squad_ep2.gui_api as ep2_gui

    ep1_chat.app.state.disable_llm_target_loop = True
    monkeypatch.setattr(ep1_chat, "test_ollama_connection", lambda verbose=False: False)
    monkeypatch.setattr(ep1_chat, "SIMULATION_API_URL", "http://127.0.0.1:1")
    try:
        with TestClient(ep2_gui.app) as client:
            data = client.get("/rooms/events?since=7").json()
            assert data["events"] == []
            assert data["seq"] == 7, "cursor must not move when nothing was fetched"
            # The socket relay closes cleanly when upstream is unreachable; the page then polls.
            with pytest.raises(Exception):
                with client.websocket_connect("/ws/rooms") as socket:
                    socket.receive_text()
    finally:
        ep1_chat.app.state.disable_llm_target_loop = False
