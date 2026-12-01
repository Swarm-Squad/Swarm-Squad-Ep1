"""Pipeline-level acceptance tests for docs/concepts/threat-behaviors.md.

These drive the real ``research.runner.step`` pipeline
(broadcast -> sign -> spoof -> packet loss -> crypto -> perceive -> controller)
so they pin the clauses that only exist once the parts are wired together:
AC-P2, AC-P6, AC-J1, AC-J2, AC-S7 and AC-C7.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from swarm_squad_ep1.algo.base import JammingZone, ObstacleType
from swarm_squad_ep1.algo.controller import UnifiedController
from swarm_squad_ep1.algo.crypto_auth import CryptoAuth
from swarm_squad_ep1.algo.mavlink import MAVLinkBus
from swarm_squad_ep1.algo.spoofing import SpoofingEngine, SpoofingZone, SpoofType
from swarm_squad_ep1.algo.v2v_channel import V2VChannelModel
from swarm_squad_ep1.research.runner import step
from swarm_squad_ep1.simulation.agents import AgentState

DT = 0.5
DESTINATION = (0.0, 60.0, 10.0)


def _make_controller(seed: int = 0, path_algorithm: str = "astar") -> UnifiedController:
    """Controller configured the way ``run_scenario`` configures it."""
    controller = UnifiedController(
        formation_type="communication_aware",
        path_algorithm=path_algorithm,
    )
    controller._channel_model = V2VChannelModel()
    controller.use_v2v_channel = True
    controller._channel_model._rng = np.random.default_rng(seed)

    # Coarse voxels keep A* affordable in a unit test (same trick run_scenario uses).
    if getattr(controller, "path_planner", None) is not None:
        planner = controller.path_planner
        planner.voxel_size = 5.0
        planner._planner_initialized = False
        planner._planner3d = None
        planner._current_obstacles = None
    return controller


def _make_agents(num_agents: int = 5, y: float = -40.0) -> dict[str, AgentState]:
    spacing = 6.0
    x0 = -spacing * (num_agents - 1) / 2.0
    agents: dict[str, AgentState] = {}
    for i in range(num_agents):
        aid = f"agent{i + 1}"
        position = [x0 + i * spacing, y, 2.0]
        state = AgentState(agent_id=aid, position=list(position), formation_role=None)
        state._prev_pos = list(position)
        agents[aid] = state
    return agents


# ---------------------------------------------------------------------------
# AC-P2 / AC-P6 - physical obstacles are visible and are never entered
# ---------------------------------------------------------------------------

ROCK_CENTER = [0.0, 10.0, 6.0]
ROCK_RADIUS = 8.0


def _rock() -> JammingZone:
    return JammingZone(
        id="rock",
        center=list(ROCK_CENTER),
        radius=ROCK_RADIUS,
        obstacle_type=ObstacleType.PHYSICAL,
    )


def _run_transit(zones: list[JammingZone], steps: int = 200, seed: int = 7):
    """Fly the swarm toward the destination; report closest approach to the rock."""
    random.seed(seed)
    np.random.seed(seed)

    controller = _make_controller(seed=seed)
    agents = _make_agents()
    center = np.array(ROCK_CENTER)

    closest = float("inf")
    for _ in range(steps):
        step(
            agents=agents,
            controller=controller,
            jamming_zones=zones,
            destination=DESTINATION,
            dt=DT,
        )
        for agent in agents.values():
            closest = min(
                closest, float(np.linalg.norm(np.array(agent.position) - center))
            )
    return closest, controller


def test_ac_p6_swarm_never_enters_a_physical_obstacle_on_its_path():
    unobstructed, _ = _run_transit([])
    obstructed, _ = _run_transit([_rock()])

    # Non-vacuous by construction: with no obstacle present the same flight path
    # goes straight through the volume the obstacle would occupy.
    assert unobstructed < ROCK_RADIUS, (
        "test is vacuous - the obstacle is not on the swarm's path "
        f"(closest approach without it: {unobstructed:.2f} m)"
    )
    assert obstructed > ROCK_RADIUS, (
        f"an agent entered the physical obstacle (closest {obstructed:.2f} m "
        f"against radius {ROCK_RADIUS} m)"
    )


def test_ac_p2_physical_obstacle_is_avoided_without_ever_being_discovered():
    """Physical zones are known from step 0: avoidance happens with no discovery."""
    obstructed, controller = _run_transit([_rock()])

    assert obstructed > ROCK_RADIUS
    assert controller.get_discovered_obstacles() == [], (
        "a physical obstacle should be visible, not discovered through comm loss"
    )


# ---------------------------------------------------------------------------
# AC-J1 / AC-J2 - jamming is invisible until sensed, and degrades comms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jam_type", [ObstacleType.LOW_JAM, ObstacleType.HIGH_JAM])
def test_ac_j2_communication_quality_drops_inside_the_field(jam_type):
    def run(active: bool) -> float:
        random.seed(11)
        np.random.seed(11)
        zone = JammingZone(
            id="jam",
            center=[0.0, -40.0, 2.0],  # squarely over the start formation
            radius=25.0,
            obstacle_type=jam_type,
        )
        zone.active = active

        controller = _make_controller(seed=11)
        agents = _make_agents()
        samples: list[float] = []
        for _ in range(20):
            step(
                agents=agents,
                controller=controller,
                jamming_zones=[zone],
                destination=DESTINATION,
                dt=DT,
            )
            samples.append(
                float(np.mean([a.communication_quality for a in agents.values()]))
            )
        return float(np.mean(samples))

    jammed = run(active=True)
    clear = run(active=False)

    assert jammed < clear, (
        f"{jam_type.value} did not degrade communication ({jammed:.4f} vs {clear:.4f})"
    )


def test_ac_j1_jamming_zone_is_not_known_before_it_is_sensed():
    """An unsensed jamming zone must not appear in the discovered list."""
    random.seed(5)
    np.random.seed(5)

    zone = JammingZone(
        id="jam",
        center=[0.0, 200.0, 10.0],  # far away, never entered
        radius=20.0,
        obstacle_type=ObstacleType.HIGH_JAM,
    )
    controller = _make_controller(seed=5)
    agents = _make_agents()

    for _ in range(10):
        step(
            agents=agents,
            controller=controller,
            jamming_zones=[zone],
            destination=(0.0, 20.0, 10.0),
            dt=DT,
        )

    assert controller.get_discovered_obstacles() == []


# ---------------------------------------------------------------------------
# AC-S7 / AC-C7 - spoofing pollutes perception, crypto stops it
# ---------------------------------------------------------------------------


def _run_spoofed(spoof_type: SpoofType, crypto_enabled: bool, steps: int = 6):
    """Run the spoofed pipeline, accumulating what perception saw over the run.

    Accumulation matters: a coordinate attack pushes the swarm out of its own
    zone, so the final step alone can look clean even though perception was
    corrupted earlier.
    """
    random.seed(13)
    np.random.seed(13)

    controller = _make_controller(seed=13)
    agents = _make_agents()

    bus = MAVLinkBus()
    bus._packet_loss_base = 0.0  # deterministic delivery; loss has its own tests
    crypto = CryptoAuth()
    crypto.enabled = crypto_enabled
    crypto.set_algorithm("hmac_sha256")
    crypto.generate_keys(list(agents))
    engine = SpoofingEngine()

    zone = SpoofingZone(
        id="sz",
        center=[0.0, -40.0, 2.0],  # covers the start formation
        radius=25.0,
        spoof_type=spoof_type,
        phantom_count=2,
        falsification_magnitude=8.0,
        coordinate_vector=[10.0, 10.0, 0.0],
    )

    offsets_seen: dict[str, list[float]] = {}
    phantoms_seen: set[str] = set()
    for _ in range(steps):
        step(
            agents=agents,
            controller=controller,
            jamming_zones=[],
            destination=DESTINATION,
            dt=DT,
            bus=bus,
            crypto=crypto,
            spoof_engine=engine,
            spoofing_zones=[zone],
        )
        offsets_seen.update(bus.get_falsification_offsets())
        phantoms_seen |= bus.get_phantom_ids()

    return crypto, offsets_seen, phantoms_seen


def test_ac_c7_crypto_on_keeps_phantoms_out_of_perception():
    crypto, _, phantoms = _run_spoofed(SpoofType.PHANTOM, crypto_enabled=True)

    assert crypto.stats.tp > 0, "no phantom was ever rejected"
    assert crypto.stats.fp == 0, "a legitimate message was rejected"
    assert phantoms == set(), "a phantom reached perceived state"


def test_ac_c7_crypto_off_lets_phantoms_into_perception():
    crypto, _, phantoms = _run_spoofed(SpoofType.PHANTOM, crypto_enabled=False)

    assert crypto.stats.fn > 0, "phantoms were not scored as false negatives"
    assert crypto.stats.rejected == 0, "crypto was off but still rejected traffic"
    assert phantoms, "phantom never reached perceived state"
    assert all(pid.startswith("phantom_") for pid in phantoms)


@pytest.mark.parametrize(
    "spoof_type", [SpoofType.POSITION_FALSIFICATION, SpoofType.COORDINATE]
)
def test_ac_s7_perception_diverges_from_truth_with_crypto_off(spoof_type):
    crypto, offsets, _ = _run_spoofed(spoof_type, crypto_enabled=False)

    assert offsets, "spoofing did not alter any perceived position"
    assert any(
        abs(component) > 1e-6 for offset in offsets.values() for component in offset
    )
    assert crypto.stats.fn > 0


@pytest.mark.parametrize(
    "spoof_type", [SpoofType.POSITION_FALSIFICATION, SpoofType.COORDINATE]
)
def test_ac_c1_crypto_on_restores_truthful_perception(spoof_type):
    crypto, offsets, _ = _run_spoofed(spoof_type, crypto_enabled=True)

    assert offsets == {}, "a falsified position survived verification"
    assert crypto.stats.tp > 0
