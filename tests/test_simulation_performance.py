"""Regression tests for the two measured causes of the slow live simulation.

Measured before the fix: A* on the hardcoded 2.0 m voxel grid (4,000,000 voxels) cost 20-48 s
of blocking search per replan, and the live loop's ``dt=0.1`` needed ~4.5x more ticks than
the research harness's ``dt=0.5`` to cross the same distance. These tests pin the fixes.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from swarm_squad_ep1 import config
from swarm_squad_ep1.algo.base import JammingZone, ObstacleType
from swarm_squad_ep1.algo.controller import UnifiedController
from swarm_squad_ep1.algo.path_planning_3d import PathPlanner3D
from swarm_squad_ep1.research.scenarios import Scenario


def test_live_loop_integrates_with_the_research_dt():
    """One system, one dt: the GUI and every published number must describe the same motion."""
    assert config.SIM_DT == Scenario(name="probe").dt == 0.5


def test_voxel_size_config_reaches_the_planner():
    """VOXEL_SIZE used to be ignored; controller.py hardcoded 2.0."""
    controller = UnifiedController(formation_type="line", path_algorithm="astar")
    assert controller.path_planner.voxel_size == config.VOXEL_SIZE
    assert config.VOXEL_SIZE >= 5.0, "the 2.0 m grid is the 20-48 s plan"


def test_one_plan_at_the_default_voxel_size_is_affordable():
    planner = PathPlanner3D(
        bounds_min=[config.X_RANGE[0], config.Y_RANGE[0], 0.0],
        bounds_max=[config.X_RANGE[1], config.Y_RANGE[1], config.Z_RANGE[1]],
        voxel_size=config.VOXEL_SIZE,
        algorithm="astar",
    )
    planner.update_obstacles([(10.0, 40.0, 10.0, 40.0)])

    started = time.perf_counter()
    path, _algo, _nodes = planner.find_path(
        np.array([0.0, -40.0, 2.0]), np.array(list(config.MISSION_END), dtype=float)
    )
    elapsed = time.perf_counter() - started

    assert path, "planner must find a route around one zone"
    assert elapsed < 5.0, (
        f"one plan took {elapsed:.1f}s; the budget is a few hundred ms"
    )


def test_async_planning_never_blocks_compute_commands():
    """Rule R1 for the planner: the control step returns while A* runs on a worker."""
    from swarm_squad_ep1.algo.v2v_channel import V2VChannelModel
    from swarm_squad_ep1.simulation.agents import AgentState

    controller = UnifiedController(
        formation_type="communication_aware", path_algorithm="astar"
    )
    controller._channel_model = V2VChannelModel()
    controller.use_v2v_channel = True
    controller.async_planning = True
    # Force the planning branch: pretend the formation has already converged.
    controller.formation_converged = True

    agents = {}
    for i in range(5):
        aid = f"agent{i + 1}"
        pos = [-12.0 + 6.0 * i, -40.0, 2.0]
        state = AgentState(agent_id=aid, position=list(pos), formation_role=None)
        state._prev_pos = list(pos)
        agents[aid] = state

    zone = JammingZone(
        id="rock",
        center=[0.0, 10.0, 6.0],
        radius=8.0,
        obstacle_type=ObstacleType.PHYSICAL,
    )

    started = time.perf_counter()
    controller.compute_commands(
        agents=agents,
        destination=(0.0, 60.0, 10.0),
        jamming_zones=[zone],
        dt=config.SIM_DT,
    )
    first_step = time.perf_counter() - started

    assert first_step < 0.5, f"compute_commands blocked for {first_step:.2f}s on a plan"
    assert controller.planning_in_flight() or controller.path_planner.paths.get(
        "swarm_center"
    )

    deadline = time.perf_counter() + 20.0
    while controller.planning_in_flight() and time.perf_counter() < deadline:
        time.sleep(0.05)
    assert not controller.planning_in_flight(), "plan never landed"
    assert controller.path_planner.paths.get("swarm_center"), "landed plan is empty"


def test_headless_runner_keeps_synchronous_planning():
    """Stage 6 rows must stay step-for-step reproducible: async is opt-in, off by default."""
    controller = UnifiedController(formation_type="line", path_algorithm="astar")
    assert controller.async_planning is False


def test_dead_movement_cap_is_gone():
    assert not hasattr(config, "MAX_MOVEMENT_PER_STEP"), (
        "a config knob nothing reads is a knob that lies"
    )


@pytest.mark.api
def test_speed_endpoint_round_trips(sim_client):
    import swarm_squad_ep1.simulation.api as sim

    default = sim_client.get("/simulation/speed").json()
    assert default["speed"] == 1.0
    assert default["sim_dt"] == config.SIM_DT
    assert {p["label"] for p in default["presets"]} == {"0.5x", "1x", "2x", "4x", "max"}

    faster = sim_client.post("/simulation/speed", json={"speed": 4}).json()
    assert faster["speed"] == 4.0
    assert faster["tick_seconds"] == pytest.approx(default["tick_seconds"] / 4)

    flat_out = sim_client.post("/simulation/speed", json={"speed": "max"}).json()
    assert flat_out["label"] == "max"
    assert flat_out["tick_seconds"] == 0.0

    assert sim_client.post("/simulation/speed", json={"speed": -1}).status_code == 400
    assert (
        sim_client.post("/simulation/speed", json={"speed": "fast"}).status_code == 400
    )

    sim_client.post("/simulation/speed", json={"speed": 1})
    assert sim.simulation_speed == 1.0
