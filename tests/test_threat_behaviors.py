"""Acceptance tests for docs/concepts/threat-behaviors.md.

Each test names the acceptance criterion it pins. These are unit-level; the
pipeline-level clauses (AC-P6, AC-J2, AC-S7, AC-C7) live in
``test_threat_scenarios.py``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from swarm_squad_ep1.algo.base import JammingZone, ObstacleType
from swarm_squad_ep1.algo.crypto_auth import CryptoAuth
from swarm_squad_ep1.algo.jamming_response import JammingResponse
from swarm_squad_ep1.algo.mavlink import MAVLinkMessage, MessageType
from swarm_squad_ep1.algo.spoofing import SpoofingEngine, SpoofingZone, SpoofType


def _zone(
    obstacle_type: ObstacleType,
    radius: float = 10.0,
    zone_id: str = "z",
    center: list[float] | None = None,
) -> JammingZone:
    return JammingZone(
        id=zone_id,
        center=list(center) if center else [0.0, 0.0, 0.0],
        radius=radius,
        obstacle_type=obstacle_type,
    )


def _position_msg(
    agent_id: str, position: list[float], spoofed: bool = False
) -> MAVLinkMessage:
    return MAVLinkMessage(
        msg_type=MessageType.GLOBAL_POSITION_INT,
        sender_id=agent_id,
        sequence=0,
        timestamp=time.time(),
        payload={
            "position": list(position),
            "velocity": [0.0, 0.0, 0.0],
            "heading": 0.0,
        },
        is_spoofed=spoofed,
    )


def _depth_position(zone: JammingZone, d_pen: float) -> list[float]:
    """Position on +x whose penetration depth equals ``d_pen``."""
    r_obs = zone.radius
    r_jam = zone.jamming_radius
    d_c = r_obs + (1.0 - d_pen) * (r_jam - r_obs)
    return [zone.center[0] + d_c, zone.center[1], zone.center[2]]


# ---------------------------------------------------------------------------
# Section 1 - zone geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "obstacle_type,kappa",
    [
        (ObstacleType.PHYSICAL, 1.0),
        (ObstacleType.LOW_JAM, 2.0),
        (ObstacleType.HIGH_JAM, 2.5),
    ],
)
def test_ac_g1_jamming_radius_scales_by_class(obstacle_type, kappa):
    zone = _zone(obstacle_type, radius=10.0)
    assert zone.jamming_radius == pytest.approx(kappa * 10.0)


def test_ac_g1_penetration_depth_bounds_and_monotonicity():
    zone = _zone(ObstacleType.LOW_JAM, radius=10.0)  # r_jam = 20

    assert zone.get_penetration_depth([20.0, 0.0, 0.0]) == 0.0
    assert zone.get_penetration_depth([25.0, 0.0, 0.0]) == 0.0
    assert zone.get_penetration_depth([10.0, 0.0, 0.0]) == 1.0
    assert zone.get_penetration_depth([0.0, 0.0, 0.0]) == 1.0

    depths = [
        zone.get_penetration_depth([d, 0.0, 0.0])
        for d in (19.0, 17.0, 15.0, 13.0, 11.0)
    ]
    assert all(0.0 < d < 1.0 for d in depths)
    assert depths == sorted(depths), "depth must increase toward the center"


def test_ac_g2_no_degradation_outside_the_field():
    for obstacle_type in ObstacleType:
        zone = _zone(obstacle_type, radius=10.0)
        outside = [zone.jamming_radius + 5.0, 0.0, 0.0]
        assert zone.get_degradation_factor(outside) == 1.0


def test_ac_g3_degradation_monotone_and_floored():
    for obstacle_type in (ObstacleType.LOW_JAM, ObstacleType.HIGH_JAM):
        zone = _zone(obstacle_type, radius=10.0)
        factors = [
            zone.get_degradation_factor([d, 0.0, 0.0])
            for d in np.linspace(zone.jamming_radius, 0.0, 12)
        ]
        for earlier, later in zip(factors, factors[1:]):
            assert later <= earlier + 1e-12, "quality must not improve going inward"
        assert min(factors) >= zone.d_min


def test_ac_g4_high_jam_degrades_harder_than_low_jam_at_equal_depth():
    low = _zone(ObstacleType.LOW_JAM, radius=10.0)
    high = _zone(ObstacleType.HIGH_JAM, radius=10.0)

    for d_pen in (0.25, 0.5, 0.75, 1.0):
        low_factor = low.get_degradation_factor(_depth_position(low, d_pen))
        high_factor = high.get_degradation_factor(_depth_position(high, d_pen))
        assert high_factor < low_factor, f"equal depth {d_pen} must favour low_jam"


# ---------------------------------------------------------------------------
# Section 2 - physical obstacles
# ---------------------------------------------------------------------------


def test_ac_p1_physical_never_degrades_communication():
    zone = _zone(ObstacleType.PHYSICAL, radius=10.0)
    for distance in (0.0, 5.0, 10.0, 15.0, 40.0):
        assert zone.get_degradation_factor([distance, 0.0, 0.0]) == 1.0
        assert zone.get_jamming_level([distance, 0.0, 0.0]) == 0.0


def test_ac_p3_repulsion_points_away_from_the_obstacle():
    handler = JammingResponse()
    zone = _zone(ObstacleType.PHYSICAL, radius=6.0)

    for angle in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        offset = np.array([np.cos(angle), np.sin(angle), 0.0])
        pos = offset * 8.0
        avoidance = handler.compute_proactive_avoidance(pos, [zone])
        assert np.dot(avoidance, offset) > 0.0, "repulsion must not point inward"


def test_ac_p3_inbound_velocity_is_turned_outward():
    handler = JammingResponse()
    zone = _zone(ObstacleType.PHYSICAL, radius=6.0)

    pos = np.array([8.0, 0.0, 0.0])
    inbound = np.array([-1.0, 0.0, 0.0])  # heading straight at the obstacle
    response = handler.compute_response(
        "a1", pos, inbound, np.array([-40.0, 0, 0]), [zone]
    )

    assert response[0] > 0.0, "response must reverse an inbound command"


def test_ac_p4_repulsion_escalates_inside_the_danger_band():
    handler = JammingResponse()
    zone = _zone(ObstacleType.PHYSICAL, radius=6.0)
    vel = np.array([0.0, 0.0, 0.0])
    goal = np.array([50.0, 0.0, 0.0])

    danger_band = zone.radius + handler.safety_margin  # 9.0
    inside = np.linalg.norm(
        handler._handle_physical(
            np.array([danger_band - 1.0, 0.0, 0.0]), vel, goal, zone, danger_band - 1.0
        )
    )
    outside = np.linalg.norm(
        handler._handle_physical(
            np.array([danger_band + 4.0, 0.0, 0.0]), vel, goal, zone, danger_band + 4.0
        )
    )
    assert inside > outside * 3.0


def test_ac_p5_avoidance_strength_ordered_by_class():
    handler = JammingResponse()
    pos = np.array([10.0, 0.0, 0.0])

    strengths = {
        obstacle_type: float(
            np.linalg.norm(
                handler.compute_proactive_avoidance(
                    pos, [_zone(obstacle_type, radius=6.0)]
                )
            )
        )
        for obstacle_type in ObstacleType
    }

    assert (
        strengths[ObstacleType.PHYSICAL]
        > strengths[ObstacleType.HIGH_JAM]
        > strengths[ObstacleType.LOW_JAM]
    )


def test_inactive_zones_exert_no_force():
    handler = JammingResponse()
    zone = _zone(ObstacleType.PHYSICAL, radius=6.0)
    zone.active = False

    avoidance = handler.compute_proactive_avoidance(np.array([7.0, 0.0, 0.0]), [zone])
    assert np.allclose(avoidance, np.zeros(3))


# ---------------------------------------------------------------------------
# Section 3 - jamming
# ---------------------------------------------------------------------------


def test_ac_j1_jamming_zones_grant_no_prior_knowledge():
    """Detection reads the agent's own position only - never the zone list."""
    handler = JammingResponse()
    zone = _zone(ObstacleType.HIGH_JAM, radius=10.0, center=[100.0, 100.0, 0.0])

    inside, effect, nearest = handler.is_inside_jamming_field(
        "a1", np.array([0.0, 0.0, 0.0]), [zone]
    )
    assert inside is False
    assert effect == 0.0
    assert nearest is None


def test_ac_j4_inside_detection_reports_zone_and_effect():
    handler = JammingResponse()
    zone = _zone(ObstacleType.LOW_JAM, radius=10.0, zone_id="low")

    inside, effect, nearest = handler.is_inside_jamming_field(
        "a1", np.array([10.0, 0.0, 0.0]), [zone]
    )
    assert inside is True
    assert effect > 0.0
    assert nearest is not None and nearest.id == "low"


def test_ac_j3_safe_position_tracked_outside_and_frozen_inside():
    handler = JammingResponse()
    zone = _zone(ObstacleType.HIGH_JAM, radius=10.0)

    first = np.array([60.0, 0.0, 0.0])
    handler.is_inside_jamming_field("a1", first, [zone])
    assert np.allclose(handler.last_safe_positions["a1"], first)

    second = np.array([40.0, 10.0, 5.0])
    handler.is_inside_jamming_field("a1", second, [zone])
    assert np.allclose(handler.last_safe_positions["a1"], second)

    # Deep inside the field the safe position must stop updating.
    handler.is_inside_jamming_field("a1", np.array([1.0, 0.0, 0.0]), [zone])
    assert np.allclose(handler.last_safe_positions["a1"], second)


def test_ac_j3_no_safe_position_recorded_when_starting_inside():
    handler = JammingResponse()
    zone = _zone(ObstacleType.HIGH_JAM, radius=10.0)

    handler.is_inside_jamming_field("a1", np.array([2.0, 0.0, 0.0]), [zone])
    assert "a1" not in handler.last_safe_positions


def test_ac_j5_trapped_high_jam_falls_back_to_safe_position():
    handler = JammingResponse()
    zone = _zone(ObstacleType.HIGH_JAM, radius=8.0)
    handler.last_safe_positions["a9"] = np.array([20.0, 0.0, 0.0])

    pos = np.array([1.0, 0.0, 0.0])  # d_c < 0.8 * r_obs -> trapped
    vel = np.array([1.0, 0.0, 0.0])
    response = handler.compute_response("a9", pos, vel, np.array([50.0, 0, 0]), [zone])

    assert np.linalg.norm(response) > np.linalg.norm(vel)
    assert response[0] > 0.0, "must head back toward the recorded safe position"


def test_ac_j5_trapped_without_safe_position_pushes_through_to_goal():
    handler = JammingResponse()
    zone = _zone(ObstacleType.HIGH_JAM, radius=8.0)

    pos = np.array([1.0, 0.0, 0.0])
    vel = np.array([1.0, 0.0, 0.0])
    goal = np.array([50.0, 0.0, 0.0])
    response = handler.compute_response("fresh", pos, vel, goal, [zone])

    assert np.linalg.norm(response) == pytest.approx(2.0, rel=1e-6)
    assert response[0] > 0.0


def test_ac_j6_low_jam_is_passable_and_never_triggers_escape():
    handler = JammingResponse()
    zone = _zone(ObstacleType.LOW_JAM, radius=8.0)

    vel = np.array([1.0, 0.0, 0.0])
    speed = float(np.linalg.norm(vel))

    for distance in (1.0, 4.0, 8.0, 12.0):
        response = handler.compute_response(
            "a1", np.array([distance, 0.0, 0.0]), vel, np.array([50.0, 0, 0]), [zone]
        )
        # Escape would return 1.5x or 2x speed; the normal path preserves speed.
        assert np.linalg.norm(response) == pytest.approx(speed, rel=1e-6)

    inside = handler.compute_proactive_avoidance(np.array([4.0, 0.0, 0.0]), [zone])
    assert np.linalg.norm(inside) > 0.0, "low_jam still nudges, it just does not flee"


# ---------------------------------------------------------------------------
# Section 4 - spoofing
# ---------------------------------------------------------------------------


def test_ac_s1_phantoms_injected_from_zone_alone():
    engine = SpoofingEngine()
    zone = SpoofingZone(
        id="pz",
        center=[0.0, 0.0, 0.0],
        radius=20.0,
        spoof_type=SpoofType.PHANTOM,
        phantom_count=3,
    )

    # No real agents anywhere near: phantoms are fake radio sources.
    out = engine.process([], [zone], {})
    assert len(out) == 3
    assert all(msg.is_spoofed for msg in out)
    assert {msg.sender_id for msg in out} == {
        "phantom_pz_1",
        "phantom_pz_2",
        "phantom_pz_3",
    }
    assert all(msg.signature is None for msg in out)


def test_ac_s2_phantoms_are_stable_and_stay_inside_the_zone():
    engine = SpoofingEngine()
    zone = SpoofingZone(
        id="pz",
        center=[5.0, -5.0, 2.0],
        radius=20.0,
        spoof_type=SpoofType.PHANTOM,
        phantom_count=2,
    )

    first = engine.get_phantom_positions([zone])
    second = engine.get_phantom_positions([zone])
    assert set(first) == set(second) == {"phantom_pz_1", "phantom_pz_2"}

    center = np.array(zone.center)
    for pid, pos in first.items():
        assert np.linalg.norm(np.array(pos) - center) < zone.radius
        # Consecutive samples must not teleport.
        assert np.linalg.norm(np.array(pos) - np.array(second[pid])) < 1.0

    # The message stream renders the same phantom ids as the overlay.
    msg_ids = {m.sender_id for m in engine.process([], [zone], {})}
    assert msg_ids == set(first)


def test_ac_s3_falsification_only_touches_in_zone_senders():
    engine = SpoofingEngine()
    zone = SpoofingZone(
        id="fz",
        center=[0.0, 0.0, 0.0],
        radius=10.0,
        spoof_type=SpoofType.POSITION_FALSIFICATION,
        falsification_magnitude=6.0,
    )

    inside_pos = [2.0, 1.0, 0.0]
    outside_pos = [60.0, 0.0, 0.0]
    messages = [
        _position_msg("inside", inside_pos),
        _position_msg("outside", outside_pos),
    ]
    positions = {"inside": inside_pos, "outside": outside_pos}

    out = {m.sender_id: m for m in engine.process(messages, [zone], positions)}

    assert out["inside"].is_spoofed is True
    assert out["inside"].payload["position"] != inside_pos
    assert out["outside"].is_spoofed is False
    assert out["outside"].payload["position"] == outside_pos


def test_ac_s4_falsification_scales_down_the_vertical_offset():
    engine = SpoofingEngine()
    zone = SpoofingZone(
        id="fz",
        center=[0.0, 0.0, 0.0],
        radius=10.0,
        spoof_type=SpoofType.POSITION_FALSIFICATION,
        falsification_magnitude=8.0,
    )

    true_pos = [1.0, 1.0, 1.0]
    horizontal: list[float] = []
    vertical: list[float] = []
    for i in range(200):
        aid = f"a{i}"
        out = engine.process([_position_msg(aid, true_pos)], [zone], {aid: true_pos})[0]
        offset = [out.payload["position"][k] - true_pos[k] for k in range(3)]
        horizontal.append(abs(offset[0]))
        vertical.append(abs(offset[2]))

    # z uses magnitude * 0.3, so the mean must be clearly smaller.
    assert np.mean(vertical) < 0.7 * np.mean(horizontal)


def test_ac_s5_coordinate_attack_shifts_every_sender_identically():
    engine = SpoofingEngine()
    vec = [10.0, -5.0, 2.0]
    zone = SpoofingZone(
        id="cz",
        center=[0.0, 0.0, 0.0],
        radius=40.0,
        spoof_type=SpoofType.COORDINATE,
        coordinate_vector=vec,
    )

    truth = {"a1": [3.0, 4.0, 1.0], "a2": [-6.0, 2.0, 5.0], "a3": [0.0, 0.0, 0.0]}
    messages = [_position_msg(aid, pos) for aid, pos in truth.items()]

    out = engine.process(messages, [zone], truth)
    assert len(out) == 3
    for msg in out:
        expected = [truth[msg.sender_id][k] + vec[k] for k in range(3)]
        assert msg.payload["position"] == expected
        assert msg.is_spoofed is True
        assert msg.signature is None


def test_ac_s6_spoofed_messages_lose_their_signature():
    engine = SpoofingEngine()
    zone = SpoofingZone(
        id="cz",
        center=[0.0, 0.0, 0.0],
        radius=40.0,
        spoof_type=SpoofType.COORDINATE,
        coordinate_vector=[1.0, 0.0, 0.0],
    )

    true_pos = [1.0, 1.0, 1.0]
    msg = _position_msg("a1", true_pos)
    msg.signature = b"\x11" * 32

    out = engine.process([msg], [zone], {"a1": true_pos})[0]
    assert out.signature is None


def test_inactive_spoofing_zone_is_a_no_op():
    engine = SpoofingEngine()
    zone = SpoofingZone(
        id="pz",
        center=[0.0, 0.0, 0.0],
        radius=20.0,
        spoof_type=SpoofType.PHANTOM,
        active=False,
    )
    assert engine.process([], [zone], {}) == []


# ---------------------------------------------------------------------------
# Section 5 - crypto
# ---------------------------------------------------------------------------


def test_ac_c1_enabled_crypto_admits_no_spoofed_message():
    auth = CryptoAuth()
    auth.enabled = True
    auth.generate_keys(["a1", "a2"])

    legit = auth.sign_message(_position_msg("a1", [0.0, 0.0, 0.0]))
    spoofed = _position_msg("a2", [9.0, 9.0, 9.0], spoofed=True)
    spoofed.signature = None

    accepted = auth.filter_messages([legit, spoofed])

    assert [m.sender_id for m in accepted] == ["a1"]
    assert not any(m.is_spoofed for m in accepted)
    assert auth.stats.tp == 1
    assert auth.stats.tn == 1
    assert auth.stats.fp == 0


def test_ac_c2_phantom_sender_has_no_key_and_is_rejected():
    auth = CryptoAuth()
    auth.enabled = True
    auth.generate_keys(["a1", "a2", "a3"])

    phantom = _position_msg("phantom_pz_1", [1.0, 1.0, 1.0], spoofed=True)
    accepted = auth.filter_messages([phantom])

    assert accepted == []
    assert auth.has_key("phantom_pz_1") is False
    assert auth.stats.tp == 1


def test_ac_c3_disabled_crypto_scores_but_never_blocks():
    auth = CryptoAuth()
    auth.enabled = False

    messages = [
        _position_msg("a1", [0.0, 0.0, 0.0]),
        _position_msg("phantom_pz_1", [1.0, 1.0, 1.0], spoofed=True),
    ]
    accepted = auth.filter_messages(messages)

    assert len(accepted) == 2
    assert auth.stats.rejected == 0
    assert auth.stats.fn == 1
    assert auth.stats.tn == 1


def test_ac_c4_forged_tag_is_a_true_positive():
    auth = CryptoAuth()
    auth.enabled = True
    auth.generate_keys(["a1"])

    forged = _position_msg("a1", [0.0, 0.0, 0.0], spoofed=True)
    forged.signature = b"\x00" * 32

    assert auth.filter_messages([forged]) == []
    assert auth.stats.tp == 1
    assert auth.stats.fp == 0


@pytest.mark.parametrize(
    "algorithm", ["hmac_sha256", "chacha20_poly1305", "aes_256_ctr"]
)
def test_ac_c5_every_algorithm_detects_tampering(algorithm):
    auth = CryptoAuth()
    auth.enabled = True
    auth.set_algorithm(algorithm)
    assert auth.algorithm == algorithm
    auth.generate_keys(["a1"])

    signed = auth.sign_message(_position_msg("a1", [1.0, 2.0, 3.0]))
    assert signed.signature is not None
    assert auth.verify_message(signed) is True

    signed.payload["position"] = [99.0, 99.0, 99.0]
    assert auth.verify_message(signed) is False


def test_ac_c5_algorithm_switch_changes_the_verifier():
    auth = CryptoAuth()
    auth.enabled = True
    auth.generate_keys(["a1"])

    auth.set_algorithm("hmac_sha256")
    signed = auth.sign_message(_position_msg("a1", [1.0, 2.0, 3.0]))

    auth.set_algorithm("chacha20_poly1305")
    assert auth.verify_message(signed) is False, "HMAC tag must not pass AEAD verify"

    auth.set_algorithm("hmac_sha256")
    assert auth.verify_message(signed) is True


def test_ac_c6_metrics_guard_empty_denominators():
    auth = CryptoAuth()
    metrics = auth.stats.to_dict()

    assert metrics["detection_rate"] == 0.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0


def test_unknown_algorithm_falls_back_to_hmac():
    auth = CryptoAuth()
    auth.set_algorithm("not_a_real_algorithm")
    assert auth.algorithm == "hmac_sha256"
