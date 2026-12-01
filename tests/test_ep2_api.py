"""Ep2 service surface: the reasoning-mode API and the dashboard shell."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from swarm_squad_ep1.algo import llm_controller as ep1_llm

pytestmark = pytest.mark.api


@pytest.fixture
def ep2_sim_client() -> Generator[TestClient, None, None]:
    import swarm_squad_ep2.sim_api as ep2_sim

    with TestClient(ep2_sim.app) as client:
        client.post("/simulation/plane/byzantine", json={"agent_id": None})
        client.post("/simulation/reasoning_mode", json={"mode": "central"})
        yield client
        client.post("/simulation/reasoning_mode", json={"mode": "central"})
        ep1_llm.reset_llm_controller()


@pytest.fixture
def ep2_gui_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[TestClient, None, None]:
    import swarm_squad_ep1.chat.app as ep1_chat
    import swarm_squad_ep2.gui_api as ep2_gui

    ep1_chat.app.state.disable_llm_target_loop = True
    monkeypatch.setattr(ep1_chat, "test_ollama_connection", lambda verbose=False: False)
    try:
        with TestClient(ep2_gui.app) as client:
            yield client
    finally:
        ep1_chat.app.state.disable_llm_target_loop = False


# ---------------------------------------------------------------------------
# Reasoning-mode API (simulation service)
# ---------------------------------------------------------------------------


def test_reasoning_mode_defaults_to_central(ep2_sim_client):
    payload = ep2_sim_client.get("/simulation/reasoning_mode").json()

    assert payload["mode"] == "central"
    assert payload["modes"] == ["central", "distributed"]
    assert payload["plane_active"] is False


def test_switching_to_distributed_activates_the_plane(ep2_sim_client):
    payload = ep2_sim_client.post(
        "/simulation/reasoning_mode",
        json={"mode": "distributed", "use_live_llm": False},
    ).json()

    assert payload["success"] is True
    assert payload["mode"] == "distributed"
    assert payload["plane_active"] is True
    assert payload["reasoners"], "distributed mode needs one reasoner per vehicle"

    # The loop must now be handed the plane rather than the blended controller.
    assert not isinstance(ep1_llm.get_llm_controller(), ep1_llm.LLMAssistanceController)


def test_unknown_mode_is_rejected(ep2_sim_client):
    response = ep2_sim_client.post(
        "/simulation/reasoning_mode", json={"mode": "psychic"}
    )
    assert response.status_code == 400


def test_stage6_corrections_are_the_defaults(ep2_sim_client):
    """The gate must ship with the settings Stage 6 measured, not the original spec."""
    payload = ep2_sim_client.get("/simulation/reasoning_mode").json()

    assert payload["sep_mode"] == "worstcase"  # S6-4: reachability-inflated separation
    assert payload["enforce_g1"] is False  # S6-3: robustness reported, not enforced
    assert payload["F"] == 1


def test_unknown_sep_mode_is_rejected(ep2_sim_client):
    response = ep2_sim_client.post(
        "/simulation/reasoning_mode", json={"sep_mode": "hopeful"}
    )
    assert response.status_code == 400


def test_byzantine_is_off_by_default_and_validated(ep2_sim_client):
    byzantine = ep2_sim_client.get("/simulation/plane/byzantine").json()
    assert byzantine["agent_id"] is None
    assert byzantine["failure_class"] is None
    assert "edge_collude" in byzantine["classes"]

    bad_class = ep2_sim_client.post(
        "/simulation/plane/byzantine",
        json={"agent_id": "agent1", "failure_class": "wishful"},
    )
    assert bad_class.status_code == 400

    unknown_agent = ep2_sim_client.post(
        "/simulation/plane/byzantine",
        json={"agent_id": "agent999", "failure_class": "extreme"},
    )
    assert unknown_agent.status_code == 404


def test_byzantine_can_target_a_real_agent(ep2_sim_client):
    agent_id = next(iter(ep2_sim_client.get("/agents").json()["agents"]))
    ep2_sim_client.post(
        "/simulation/reasoning_mode",
        json={"mode": "distributed", "use_live_llm": False},
    )

    response = ep2_sim_client.post(
        "/simulation/plane/byzantine",
        json={"agent_id": agent_id, "failure_class": "edge_collude"},
    )
    assert response.status_code == 200
    assert response.json()["agent_id"] == agent_id

    status = ep2_sim_client.get("/simulation/plane/status").json()
    assert status["reasoners"][agent_id]["kind"] == "byzantine"


def test_phantoms_are_not_treated_as_vehicles(ep2_sim_client):
    """A phantom is a spoofed radio source; it carries no reasoning agent.

    Spoofing injects ``phantom_*`` ids into ``/agents``, and handing one a reasoner (or
    letting it be the Byzantine target) would model an attacker's fiction as a vehicle.
    """
    ep2_sim_client.post(
        "/simulation/spoofing_zones",
        json={
            "center": [20, 60, 5],
            "radius": 18,
            "spoof_type": "phantom",
            "phantom_count": 2,
        },
    )
    ep2_sim_client.post(
        "/simulation/reasoning_mode",
        json={"mode": "distributed", "use_live_llm": False},
    )

    status = ep2_sim_client.get("/simulation/plane/status").json()
    assert status["reasoners"], "expected reasoners for the real vehicles"
    assert not [name for name in status["reasoners"] if name.startswith("phantom_")]

    rejected = ep2_sim_client.post(
        "/simulation/plane/byzantine",
        json={"agent_id": "phantom_zone_1_1", "failure_class": "extreme"},
    )
    assert rejected.status_code == 404


async def test_distributed_run_advances_the_real_simulation_loop():
    """Drive Ep1's own loop with the plane installed.

    The loop runs as an asyncio task, so an AttributeError inside it is swallowed: the
    simulation stops silently with ``running`` still true and zero steps recorded. That is
    how a missing member on the plane presents, and only the real loop catches it -- the
    headless ``research.runner.step`` pipeline does not touch the same members.
    """
    import asyncio

    import swarm_squad_ep1.simulation.api as sim
    import swarm_squad_ep2.sim_api as ep2_sim
    from swarm_squad_ep2.reasoning import get_reasoning_manager

    with TestClient(ep2_sim.app) as client:
        client.post(
            "/simulation/reasoning_mode",
            json={"mode": "distributed", "use_live_llm": False},
        )
        manager = get_reasoning_manager()
        assert manager.plane is not None

        sim.simulation_running = True
        task = asyncio.create_task(sim.run_simulation_loop([0.0, 60.0, 10.0]))
        try:
            await asyncio.sleep(3.0)
            assert not task.done(), (
                "the loop stopped early; retrieve its exception: "
                f"{task.exception() if task.done() else None}"
            )
            assert sim.simulation_results["steps"] > 0, (
                "the loop never completed a step"
            )
            assert manager.plane.round_k > 0
            assert len(manager.plane.audit_trail) >= len(
                [a for a in sim.agent_states if not a.startswith("phantom_")]
            )
        finally:
            sim.simulation_running = False
            await asyncio.sleep(0.3)
            if not task.done():
                task.cancel()
            client.post("/simulation/reasoning_mode", json={"mode": "central"})
            client.post("/simulation/reset")


@pytest.mark.parametrize(
    ("mode", "sep_mode", "must_complete"),
    [
        ("central", None, True),
        ("distributed", "static", True),
        ("distributed", "worstcase", False),
    ],
)
async def test_jammed_mission_arrives_in_both_reasoning_modes(
    mode, sep_mode, must_complete
):
    """A `low_jam` zone on the transit path, LLM on, max speed: the swarm must *arrive*.

    Before the band hold (ADR 006), distributed mode reached the target's x-y in a third of
    central mode's steps and then hovered 2 m under it forever, because the gate flew to the
    altitude-band centre and Ep1's completion check is a 3D distance. So every arm must end
    up at destination altitude, not at the band centre.

    Whether the run *ends* depends on the separation clause: central and `static` complete;
    the sound `worstcase` clause brake-locks a converged formation near the goal (Stage 6
    S6-4), and whether it squeezes under Ep1's 1 m centroid test depends on packet-loss
    randomness. That arm is asserted on arrival, not completion.
    """
    import asyncio
    import math
    import time

    import swarm_squad_ep1.simulation.api as sim
    import swarm_squad_ep2.sim_api as ep2_sim
    from swarm_squad_ep2.reasoning import get_reasoning_manager

    destination = [35.0, 150.0, 30.0]
    with TestClient(ep2_sim.app) as client:
        client.post("/simulation/reset")
        for zone in client.get("/jamming_zones").json()["zones"]:
            client.delete(f"/jamming_zones/{zone['id']}")
        client.delete("/spoofing_zones")
        client.post(
            "/jamming_zones",
            json={
                "center": [-5.0, 70.0, 10.0],
                "radius": 20.0,
                "obstacle_type": "low_jam",
            },
        )
        client.post("/simulation/plane/byzantine", json={"agent_id": None})
        client.post("/simulation/llm_assistance", json={"enabled": True})
        payload = {"mode": mode, "use_live_llm": False}
        if sep_mode:
            payload["sep_mode"] = sep_mode
        client.post("/simulation/reasoning_mode", json=payload)
        client.post("/simulation/speed", json={"speed": "max"})
        if mode == "distributed":
            assert get_reasoning_manager().plane is not None

        def centroid():
            vehicles = [
                a for k, a in sim.agent_states.items() if not k.startswith("phantom_")
            ]
            n = len(vehicles)
            return [sum(float(a.position[i]) for a in vehicles) / n for i in range(3)]

        sim.simulation_running = True
        sim.simulation_results["destination_reached"] = False
        task = asyncio.create_task(sim.run_simulation_loop(destination))
        deadline = time.monotonic() + (240.0 if must_complete else 90.0)
        try:
            while time.monotonic() < deadline and not task.done():
                if not must_complete:
                    c = centroid()
                    if math.hypot(c[0] - destination[0], c[1] - destination[1]) < 3.0:
                        break
                await asyncio.sleep(0.5)
            if task.done():
                assert task.exception() is None
            c = centroid()
            if must_complete:
                assert task.done(), (
                    f"{mode}/{sep_mode}: loop still running after "
                    f"{sim.simulation_results['steps']} steps, centroid {c}"
                )
                assert sim.simulation_results["destination_reached"] is True
            else:
                assert math.hypot(c[0] - destination[0], c[1] - destination[1]) < 3.0, (
                    f"{mode}/{sep_mode} never arrived: centroid {c}"
                )
            # The band hold: the swarm sits at destination altitude, not at the band centre.
            assert abs(c[2] - destination[2]) < 1.5, f"centroid altitude {c[2]:.2f} m"
            if mode == "distributed":
                stats = get_reasoning_manager().plane.get_stats()
                assert stats.get("alt_handbacks", 0) > 0, (
                    "the plane never handed altitude back inside the destination band"
                )
        finally:
            sim.simulation_running = False
            await asyncio.sleep(0.2)
            if not task.done():
                task.cancel()
            client.post("/simulation/speed", json={"speed": 1})
            client.post(
                "/simulation/reasoning_mode",
                json={"mode": "central", "sep_mode": "worstcase"},
            )
            client.post("/simulation/reset")


def test_plane_observability_endpoints_are_empty_in_central_mode(ep2_sim_client):
    assert ep2_sim_client.get("/simulation/plane/audit").json()["entries"] == []
    assert ep2_sim_client.get("/simulation/plane/records").json()["records"] == []
    assert ep2_sim_client.get("/simulation/plane/digests").json()["digests"] == {}


def test_ep1_endpoints_are_untouched_by_the_ep2_service(ep2_sim_client):
    """Ep2 adds routes to Ep1's app; nothing Ep1 offered may regress."""
    assert ep2_sim_client.get("/agents").status_code == 200
    assert ep2_sim_client.get("/simulation/state").status_code == 200
    assert ep2_sim_client.get("/jamming_zones").status_code == 200
    assert ep2_sim_client.get("/protocol_stats").status_code == 200


# ---------------------------------------------------------------------------
# Dashboard shell (GUI service)
# ---------------------------------------------------------------------------


def test_ep2_dashboard_is_the_digital_dialogue_with_three_tabs(ep2_gui_client):
    response = ep2_gui_client.get("/")
    assert response.status_code == 200
    html = response.text

    assert "The Digital Dialogue" in html
    for tab in ("tab-simulation", "tab-dialogue", "tab-analysis"):
        assert f'id="{tab}"' in html, f"missing {tab}"
    for element in (
        "channel-list",
        "room-operator",
        "room-feed",
        "room-users",
        "reasoning-mode-select",
        "byzantine-agent-select",
        "speed-presets",
        "theme-toggle",
        "scene-container",
    ):
        assert f'id="{element}"' in html, f"missing {element}"


def test_ep2_shell_keeps_every_id_ep1_binds(ep2_gui_client):
    """app.js binds controls by id; the tab redesign is a DOM reorganization, not a rewrite.

    Every id in Ep1's page must be present exactly once in Ep2's, or a control silently
    stops working while looking fine.
    """
    import re

    import swarm_squad_ep1.chat.app as ep1_chat

    ep1_html = (ep1_chat.STATIC_DIR / "index.html").read_text()
    ep2_html = ep2_gui_client.get("/").text

    def ids(html: str) -> list[str]:
        return re.findall(r'\bid="([A-Za-z0-9_-]+)"', html)

    ep1_ids = set(ids(ep1_html))
    ep2_counts: dict[str, int] = {}
    for i in ids(ep2_html):
        ep2_counts[i] = ep2_counts.get(i, 0) + 1

    missing = sorted(ep1_ids - set(ep2_counts))
    assert not missing, f"Ep2 shell dropped ids Ep1 binds: {missing}"
    duplicates = sorted(i for i, c in ep2_counts.items() if c > 1)
    assert not duplicates, f"duplicate ids: {duplicates}"


def test_ep2_shell_markup_is_balanced(ep2_gui_client):
    """A stray closing tag in a lifted block once pushed the Start bar out of the rail."""
    import re

    html = ep2_gui_client.get("/").text

    def balance(fragment: str) -> int:
        return len(re.findall(r"<div\b", fragment)) - len(
            re.findall(r"</div>", fragment)
        )

    assert balance(html) == 0
    for section in ("tab-simulation", "tab-dialogue", "tab-analysis"):
        start = html.index(f'id="{section}"')
        end = html.index("</section>", start)
        assert balance(html[start:end]) == 0, f"{section} has unbalanced <div>s"


def test_only_the_operator_room_has_an_input(ep2_gui_client):
    """ADR 003: a human must not be able to fabricate a peer proposal."""
    html = ep2_gui_client.get("/").text

    dialogue = html.split('id="tab-dialogue"', 1)[1].split('id="tab-analysis"', 1)[0]
    operator_room = dialogue.split('id="room-operator"', 1)[1].split(
        'id="room-feed"', 1
    )[0]
    assert 'id="chat-input"' in operator_room
    assert 'id="chat-send"' in operator_room

    machine_rooms = dialogue.split('id="room-feed"', 1)[1]
    assert "<input" not in machine_rooms
    assert "<textarea" not in machine_rooms


def test_ep2_assets_are_cache_busted(ep2_gui_client):
    html = ep2_gui_client.get("/").text

    assert "/ep2/static/js/ep2.js?v=" in html
    for asset in ("scene3d.js", "chat.js", "app.js"):
        assert f"/static/js/{asset}?v=" in html


def test_ep2_shell_design_discipline(ep2_gui_client):
    """The rules the redesign committed to, checked mechanically.

    One icon family (Phosphor; Lucide placeholders are converted by the shim, so none may
    remain in the served markup), one type family (Geist, vendored), no em- or en-dash in
    anything the operator reads, and the three episode titles the tabs swap between.
    """
    html = ep2_gui_client.get("/").text
    js = ep2_gui_client.get("/ep2/static/js/ep2.js").text

    assert "data-lucide" not in html
    assert "unpkg.com/lucide" not in html
    for text in (html, js):
        assert "\u2014" not in text and "\u2013" not in text, (
            "em/en-dash in operator-facing text"
        )

    assert "<title>Swarm Squad Ep2 - Surviving The Jam</title>" in html
    for title in ("Surviving The Jam", "The Digital Dialogue", "The Debrief"):
        assert title in js

    # Vendored assets are served by the Ep2 static mount.
    for path in (
        "/ep2/static/css/ep2.css",
        "/ep2/static/js/icons.js",
        "/ep2/static/vendor/phosphor/regular.css",
        "/ep2/static/vendor/geist/GeistVariable.woff2",
        "/ep2/static/vendor/uplot/uPlot.min.js",
    ):
        assert ep2_gui_client.get(path).status_code == 200, path

    # Participant-first channels: the rail and the three room kinds per participant.
    assert 'id="participant-rail"' in html
    for room in ("telemetry", "neighbours", "my-llm", "proposals", "peers", "gate"):
        assert f'label: "{room}"' in js, room
    # The separation clause is an operator knob now (S6-4 liveness cost is a choice).
    assert 'id="sep-mode-select"' in html


def test_ep2_static_and_ep1_fallback_both_serve(ep2_gui_client):
    ep2_asset = ep2_gui_client.get("/ep2/static/js/ep2.js")
    assert ep2_asset.status_code == 200
    assert "Ep2" in ep2_asset.text

    # Ep1's app is mounted as the fallback, so its assets and endpoints still work.
    ep1_asset = ep2_gui_client.get("/static/js/app.js")
    assert ep1_asset.status_code == 200
    assert ep2_gui_client.get("/health").status_code == 200
    assert ep2_gui_client.get("/tools").status_code == 200


def test_plane_proxies_degrade_without_the_simulation_service(
    ep2_gui_client, monkeypatch
):
    """The dashboard must stay usable when the simulation API is unreachable."""
    import swarm_squad_ep1.chat.app as ep1_chat

    # Point the proxy at a port nothing is listening on.
    monkeypatch.setattr(ep1_chat, "SIMULATION_API_URL", "http://127.0.0.1:1")

    audit = ep2_gui_client.get("/simulation/plane/audit")
    assert audit.json()["entries"] == []

    records = ep2_gui_client.get("/simulation/plane/records")
    assert records.json()["records"] == []

    status = ep2_gui_client.get("/simulation/plane/status")
    assert status.json()["plane_active"] is False
