"""Ep2: the promoted plane, the split-plane reasoner, and the mode manager."""

from __future__ import annotations

import pytest

from swarm_squad_ep1.algo import llm_controller as ep1_llm
from swarm_squad_ep2 import render
from swarm_squad_ep2.plane import aggregation as AG
from swarm_squad_ep2.plane import override_gate as OG
from swarm_squad_ep2.plane import swarm_bridge as SB
from swarm_squad_ep2.reasoners import ALLOWED_INTENTS, SplitPlaneReasoner
from swarm_squad_ep2.reasoning import (
    MODE_CENTRAL,
    MODE_DISTRIBUTED,
    ReasoningModeManager,
)


@pytest.fixture(autouse=True)
def _restore_ep1_controller():
    yield
    ep1_llm.reset_llm_controller()


def _context(sev: float = 0.8, vid: int = 0) -> SB.Context:
    return SB.Context(
        vid=vid,
        pos=(0.0, 0.0, 2.0),
        vel=(0.0, 0.0, 0.0),
        dest=(0.0, 60.0, 10.0),
        sev=sev,
        linkq=1.0 - sev,
        neighbours=((5.0, 0.0, 2.0), (-5.0, 0.0, 2.0)),
        round_k=3,
    )


# ---------------------------------------------------------------------------
# The promotion must not have forked the paper harness
# ---------------------------------------------------------------------------


def test_research_harness_runs_the_promoted_plane():
    """The paper harness and the product must run one implementation, not a copy.

    The Stage 5 red-team and the Stage 6 demo now live inside the package and import the
    promoted modules directly, so a sweep that mutates ``override_gate.TAU_B`` changes the
    code the live plane calls too.
    """
    from swarm_squad_ep2.research import demo_stage6, redteam, research_root

    assert redteam.OG is OG
    assert redteam.admission_gate_v2 is AG.admission_gate_v2
    assert callable(demo_stage6.main)
    assert callable(redteam.main)
    # Specs and results moved with the harness: the generators must find them.
    assert (research_root() / "results" / "stage6_grid.csv").exists()
    assert (research_root() / "integration_spec.md").exists()


def test_stage3_wire_format_is_unchanged():
    assert OG.NBITS == 67
    assert OG.NBYTES == 9
    assert OG.TAU_B == 16
    assert AG.quorum_size(1, 1.0) == 3  # 2F+1 at kappa = 1

    record = SB.make_record(
        3, 7, "egress_bearing", 2.06, 0.78, 9.0, 0.75, 0.31, 3, "jam_egress"
    )
    assert OG.unpack(OG.pack(record)) == record


def test_req_auth_cannot_express_operator_authority():
    """Finding S6-6: the self-certification attack has no wire representation."""
    record = SB.make_record(1, 1, "egress_bearing", 0.0, 0.5, 5.0, 0.5, 0.5, 3, "clear")
    assert SB.wire_valid(record) is True

    record["req_auth"] = 4
    assert SB.wire_valid(record) is False
    with pytest.raises(Exception):
        OG.pack(record)


def test_honest_proposal_uses_a_shared_referent():
    """Finding S6-2: bearing is centroid to destination, not ego to destination.

    Two vehicles at different points with the same perceived swarm must agree, or no
    consistent quorum can ever form.
    """
    swarm = ((0.0, 0.0, 2.0), (10.0, 0.0, 2.0), (-10.0, 0.0, 2.0))
    reasoner = SB.HonestReasoner()

    bearings = []
    for index, position in enumerate(swarm):
        others = tuple(p for j, p in enumerate(swarm) if j != index)
        ctx = SB.Context(
            vid=index,
            pos=position,
            vel=(0.0, 0.0, 0.0),
            dest=(0.0, 200.0, 10.0),
            sev=0.9,
            linkq=0.2,
            neighbours=others,
            round_k=1,
        )
        bearings.append(reasoner.propose(ctx)["bearing"])

    spread = max(OG.circ_dist(a, b) for a in bearings for b in bearings)
    assert spread <= OG.TAU_B, f"honest vehicles disagree by {spread} units"


# ---------------------------------------------------------------------------
# Split-plane reasoner (finding S6-5, ADR 002)
# ---------------------------------------------------------------------------


def test_split_plane_falls_back_without_a_model():
    reasoner = SplitPlaneReasoner("agent1", client=None)
    ctx = _context()

    record = reasoner.propose(ctx)

    assert record == SB.HonestReasoner().propose(ctx)
    assert reasoner.fallbacks == 1
    assert reasoner.last_source == "fallback"


def test_split_plane_keeps_geometry_from_the_flight_computer():
    """The model chooses intent and authority; every numeric field stays local."""

    def client(_system, _user):
        return '{"i": "hold", "r": 1}'

    reasoner = SplitPlaneReasoner("agent1", client=client, blocking=True)
    # Below the wide-jam cap the flight computer emits egress, which the model may replace.
    ctx = _context(sev=0.4)
    baseline = reasoner.flight_computer(ctx)

    record = reasoner.propose(ctx)

    assert reasoner.last_source == "llm"
    assert record["intent"] == SB.INTENT["hold"]
    assert record["req_auth"] == 1
    for field in ("bearing", "speed", "alt_band"):
        assert record[field] == baseline[field], (
            f"{field} must come from the flight computer"
        )


def test_split_plane_rationale_stays_evidence_derived():
    """A rationale is a reason, not a restatement of the chosen intent.

    Inferring "inside jamming zone" from an ``egress_bearing`` choice would let the audit
    log and the operator channel claim jamming that was never sensed.
    """

    def client(_system, _user):
        return '{"i": "egress_bearing", "r": 3}'

    reasoner = SplitPlaneReasoner("agent1", client=client, blocking=True)
    clear = _context(sev=0.0)

    record = reasoner.propose(clear)

    assert record["intent"] == SB.INTENT["egress_bearing"]
    assert record["rationale"] == reasoner.flight_computer(clear)["rationale"]
    assert record["rationale"] == SB.RATIONALE["formation_hold"]
    assert "inside jamming zone" not in render.render(record, "agent1")


def test_split_plane_never_asks_the_model_for_geometry():
    captured = {}

    def client(system, user):
        captured["system"] = system
        captured["user"] = user
        return '{"i": "egress_bearing", "r": 3}'

    reasoner = SplitPlaneReasoner("agent1", client=client, blocking=True)
    reasoner.propose(_context())

    assert "do NOT compute or output any geometry" in captured["system"]
    assert "Flight computer proposes heading" in captured["user"]
    # The reply schema exposes only the two discrete fields.
    assert set(ALLOWED_INTENTS) == {"maintain_formation", "egress_bearing", "hold"}


@pytest.mark.parametrize(
    "reply",
    ['{"i": "not_an_intent", "r": 3}', "no json here", '{"r": 3}', ""],
)
def test_split_plane_falls_back_on_unusable_replies(reply):
    reasoner = SplitPlaneReasoner("agent1", client=lambda _s, _u: reply, blocking=True)
    ctx = _context()

    assert reasoner.propose(ctx) == SB.HonestReasoner().propose(ctx)
    assert reasoner.parse_fail == 1


def test_split_plane_falls_back_when_the_model_raises():
    def client(_system, _user):
        raise TimeoutError("model unreachable")

    reasoner = SplitPlaneReasoner("agent1", client=client, blocking=True)
    ctx = _context()

    assert reasoner.propose(ctx) == SB.HonestReasoner().propose(ctx)
    assert reasoner.fallbacks == 1


def test_split_plane_never_blocks_the_control_loop():
    """R1: L1 must not wait on L3. A slow model costs no control-loop time."""
    import time

    def slow_client(_system, _user):
        time.sleep(1.5)
        return '{"i": "hold", "r": 1}'

    reasoner = SplitPlaneReasoner("agent1", client=slow_client)
    ctx = _context()

    started = time.perf_counter()
    record = reasoner.propose(ctx)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.3, f"propose blocked for {elapsed:.2f}s"
    # Until the answer lands the vehicle flies the doctrine.
    assert record == SB.HonestReasoner().propose(ctx)
    assert reasoner.last_source == "fallback"

    # Once it lands, the decision is applied without another call.
    deadline = time.perf_counter() + 5.0
    while reasoner.parse_ok == 0 and time.perf_counter() < deadline:
        time.sleep(0.05)
    assert reasoner.parse_ok == 1

    later = reasoner.propose(_context(sev=0.4))
    assert later["intent"] == SB.INTENT["hold"]
    assert reasoner.last_source == "llm"
    assert reasoner.calls == 1, "the decision must be reused within its round window"


def test_split_plane_cannot_cancel_the_hold_or_force_an_override():
    """The measured 3B failure: egress at authority 3 on every step.

    That answer must not delete an ingress hold, and must not request an override
    the flight computer did not.
    """

    def client(_system, _user):
        return '{"i": "egress_bearing", "r": 3}'

    reasoner = SplitPlaneReasoner("agent1", client=client, blocking=True)
    heavy = _context(sev=0.9)
    base = reasoner.flight_computer(heavy)
    assert base["intent"] == SB.INTENT["ingress_bearing"]

    record = reasoner.propose(heavy)

    assert record["intent"] == SB.INTENT["ingress_bearing"]
    assert record["req_auth"] == base["req_auth"]
    for field in ("bearing", "speed", "alt_band"):
        assert record[field] == base[field]

    calm = SplitPlaneReasoner("agent1", client=client, blocking=True)
    clear = _context(sev=0.0)
    clear_base = calm.flight_computer(clear)
    assert clear_base["req_auth"] == 1

    kept = calm.propose(clear)

    assert kept["req_auth"] == 1
    assert kept["intent"] == SB.INTENT["egress_bearing"]


def test_split_plane_refreshes_its_decision_once_per_round_window():
    calls = {"n": 0}

    def client(_system, _user):
        calls["n"] += 1
        return '{"i": "hold", "r": 1}'

    reasoner = SplitPlaneReasoner(
        "agent1", client=client, blocking=True, decision_period=10
    )

    for round_k in range(1, 26):
        ctx = _context()
        ctx = SB.Context(**{**ctx.__dict__, "round_k": round_k})
        reasoner.propose(ctx)

    # Rounds 1, 11 and 21 fall outside the previous window.
    assert calls["n"] == 3


# ---------------------------------------------------------------------------
# R2 -> R3 rendering
# ---------------------------------------------------------------------------


def test_render_produces_the_worked_example_shape():
    """R3 must show the *decoded* record, i.e. exactly what the peers saw.

    The fields are quantised on the wire (severity to 1/16, bearing to 360/512), so a
    severity of 0.75 renders as 0.73. Rendering the pre-quantisation input instead would
    show the operator something no peer received.
    """
    record = SB.make_record(
        3, 7, "egress_bearing", 2.06, 0.78, 9.0, 0.75, 0.31, 3, "jam_egress"
    )
    sentence = render.render(record, "agent3")

    assert sentence.startswith("agent3 (sev 0.73, link 0.33): egress on 118.1°")
    assert "at 0.77 v_max" in sentence
    assert "Inside jamming zone, peer unreachable, formation degrading." in sentence
    assert sentence.endswith("Requests A3.")
    assert "\u2014" not in sentence  # the sentence is shown in the UI: no em-dash

    # Every rendered quantity must be recoverable from the packed bytes alone.
    assert render.render(OG.unpack(OG.pack(record)), "agent3") == sentence


def test_describe_record_exposes_decoded_fields():
    record = SB.make_record(
        1, 2, "maintain_formation", 0.0, 0.6, 5.0, 0.1, 0.9, 1, "formation_hold"
    )
    described = render.describe_record(record, "agent1")

    assert described["intent"] == "maintain_formation"
    assert described["req_auth"] == "A1"
    assert 0.0 <= described["speed_frac"] <= 1.0
    assert described["render"]


# ---------------------------------------------------------------------------
# Mode manager
# ---------------------------------------------------------------------------


def test_central_mode_restores_the_ep1_controller():
    manager = ReasoningModeManager()
    manager.set_mode(MODE_CENTRAL)

    installed = manager.install(agent_ids=["agent1"], controller=object())

    assert manager.plane is None
    assert isinstance(installed, ep1_llm.LLMAssistanceController)
    assert ep1_llm.get_llm_controller() is installed


def test_distributed_mode_installs_the_plane_through_the_ep1_seam():
    manager = ReasoningModeManager()
    manager.set_mode(MODE_DISTRIBUTED)
    manager.use_live_llm = False

    plane = manager.install(
        agent_ids=["agent1", "agent2", "agent3"],
        controller=object(),
        destination=(0.0, 60.0, 10.0),
    )

    assert plane is manager.plane
    assert ep1_llm.get_llm_controller() is plane
    # The simulation loop only ever calls these four.
    for method in (
        "check_agents_needing_assistance",
        "request_guidance",
        "get_guidance",
        "apply_guidance",
    ):
        assert callable(getattr(plane, method))


def _vehicle(agent_id, pos, link=1.0):
    from types import SimpleNamespace

    return SimpleNamespace(
        agent_id=agent_id,
        position=list(pos),
        velocity=[0.0, 0.0, 0.0],
        communication_quality=link,
        jammed=link < 0.5,
        is_phantom=False,
    )


def test_band_hold_hands_altitude_back_inside_the_destination_band():
    """Inside the destination's altitude band, u_z is the flight computer's, not the gate's.

    The gate decodes a proposal to the band *centre* (28 m for band 3), which parks the
    swarm under a 30 m destination forever. Live, the metres inside the band belong to the
    inherited controller. Outside the band the gate's altitude stands.
    """
    manager = ReasoningModeManager()
    manager.set_mode(MODE_DISTRIBUTED)
    manager.use_live_llm = False
    plane = manager.install(
        agent_ids=["agent1", "agent2", "agent3"],
        controller=object(),
        destination=(35.0, 150.0, 30.0),
    )
    dt = plane.env.dt

    # Inside band 3 (24-32 m) with the destination at 30 m: base says climb 0.1 m/step.
    agents = {
        "agent1": _vehicle("agent1", (35.0, 148.0, 28.0)),
        "agent2": _vehicle("agent2", (33.0, 150.0, 28.0)),
        "agent3": _vehicle("agent3", (37.0, 150.0, 28.0)),
    }
    plane.check_agents_needing_assistance(agents)
    base = [0.0, 0.2, 0.1]
    out = plane.apply_guidance("agent1", base, plane.get_guidance("agent1"), 1.0)
    assert out[2] == pytest.approx(0.1)
    assert plane.audit_trail[-1]["alt_handback"] is True
    assert plane.get_stats()["alt_handbacks"] == 1

    # Base asks for more than vz_max: clipped, still handed back, still in the envelope.
    out = plane.apply_guidance(
        "agent2", [0.0, 0.2, 5.0], plane.get_guidance("agent2"), 1.0
    )
    assert out[2] == pytest.approx(plane.env.vz_max * dt)
    assert OG.verify(
        (out[0] / dt, out[1] / dt, out[2] / dt),
        plane._pending_state["agent2"],
        plane.env,
    )

    # Outside the destination band (band 1, 8-16 m): the gate's altitude stands.
    agents_low = {
        "agent1": _vehicle("agent1", (35.0, 100.0, 12.0)),
        "agent2": _vehicle("agent2", (33.0, 102.0, 12.0)),
        "agent3": _vehicle("agent3", (37.0, 102.0, 12.0)),
    }
    plane.check_agents_needing_assistance(agents_low)
    gate_only = plane.apply_guidance(
        "agent1", [0.0, 0.2, 0.0], plane.get_guidance("agent1"), 1.0
    )
    assert plane.audit_trail[-1]["alt_handback"] is False
    # The gate flies toward the band centre (12 m is the centre, so it holds), not the base.
    assert gate_only[2] == pytest.approx(0.0, abs=1e-9)


def test_plane_satisfies_the_whole_assistance_controller_surface():
    """The simulation *loop* calls four methods; Ep1's *API* calls more.

    Installing a plane that only implements the loop's four takes down
    /simulation/state, /llm_activity, /llm_context and /visualization with
    AttributeError, so the surface is pinned here against the Ep1 controller itself.
    """
    manager = ReasoningModeManager()
    manager.set_mode(MODE_DISTRIBUTED)
    manager.use_live_llm = False
    plane = manager.install(agent_ids=["agent1", "agent2"], controller=object())

    required = (
        "_active_guidance",
        "apply_guidance",
        "block_agent",
        "check_agents_needing_assistance",
        "get_active_guidance_for_visualization",
        "get_current_context",
        "get_guidance",
        "get_recent_activity",
        "get_stats",
        "get_status",
        "request_guidance",
        "set_enabled",
        "unblock_agent",
    )
    for member in required:
        assert hasattr(plane, member), f"plane is missing {member}"
        assert hasattr(
            ep1_llm.LLMAssistanceController, member.lstrip("_")
        ) or member.startswith("_")

    # Shapes the API relies on.
    assert isinstance(plane.get_status(), dict)
    assert isinstance(plane.get_active_guidance_for_visualization(), list)
    assert isinstance(plane.get_recent_activity(limit=5), list)
    assert isinstance(plane.get_stats(), dict)

    context = plane.get_current_context(agents={}, jamming_zones=[], spoofing_zones=[])
    for key in (
        "enabled",
        "pt_threshold",
        "agents_being_assisted",
        "active_guidance",
        "jamming_zones",
        "spoofing_zones",
    ):
        assert key in context, f"context is missing {key}"

    # An operator command must be able to take a vehicle off the plane.
    plane.block_agent("agent1")
    assert plane.is_blocked("agent1") is True
    plane.unblock_agent("agent1")
    assert plane.is_blocked("agent1") is False

    plane.set_enabled(False)
    assert plane.enabled is False

    # The API deletes straight out of this dict.
    plane._active_guidance["agent1"] = {"agent_id": "agent1"}
    del plane._active_guidance["agent1"]


def test_switching_back_to_central_removes_the_plane():
    manager = ReasoningModeManager()
    manager.set_mode(MODE_DISTRIBUTED)
    manager.use_live_llm = False
    manager.install(agent_ids=["agent1", "agent2"], controller=object())

    manager.set_mode(MODE_CENTRAL)

    assert manager.plane is None
    assert isinstance(ep1_llm.get_llm_controller(), ep1_llm.LLMAssistanceController)


def test_byzantine_agent_gets_a_byzantine_reasoner():
    manager = ReasoningModeManager()
    manager.set_mode(MODE_DISTRIBUTED)
    manager.use_live_llm = False
    manager.set_byzantine("agent2", "edge_collude")

    plane = manager.install(
        agent_ids=["agent1", "agent2", "agent3"], controller=object()
    )

    assert plane.reasoners["agent2"].kind == "byzantine"
    assert plane.reasoners["agent1"].kind == "honest"
    assert manager.status()["byzantine"]["agent_id"] == "agent2"


def test_unknown_mode_and_failure_class_are_rejected():
    manager = ReasoningModeManager()

    with pytest.raises(ValueError):
        manager.set_mode("telepathy")
    with pytest.raises(ValueError):
        manager.set_byzantine("agent1", "not_a_failure_class")


def test_byzantine_can_be_switched_off():
    manager = ReasoningModeManager()
    manager.set_byzantine("agent2", "extreme")
    manager.set_byzantine(None, None)

    assert manager.byzantine_agent is None
    assert manager.status()["byzantine"]["failure_class"] is None
