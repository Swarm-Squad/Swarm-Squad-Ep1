"""TVT follow-on: frozen protocol, blend pair, range residual, signed insider."""

from __future__ import annotations

import math

from swarm_squad_ep1.algo.v2v_channel import ChannelParams, V2VChannelModel
from swarm_squad_ep2.plane.range_residual import (
    FROZEN_D0_M,
    FROZEN_N_LOS,
    FROZEN_PL0_DB,
    FROZEN_SIGMA_LOS_DB,
    FROZEN_TX_POWER_DBM,
    implied_range_m,
    range_tolerance_m,
    report_consistent,
)
from swarm_squad_ep2.research.tvt_campaign import separation_pair, spoof_matrix_rows
from swarm_squad_ep2.research.tvt_protocol import (
    DESTINATION,
    LOW_JAM_RADIUS_M,
    N_AGENTS,
    N_SCENARIOS,
    PAPER_W_MAX,
    PAPER_W_MIN,
    family,
    scenario_for,
)


def test_frozen_channel_matches_the_range_check():
    params = ChannelParams()
    assert params.tx_power == FROZEN_TX_POWER_DBM
    assert params.pl0 == FROZEN_PL0_DB
    assert params.d0 == FROZEN_D0_M
    assert params.n_los == FROZEN_N_LOS
    assert params.sigma_los == FROZEN_SIGMA_LOS_DB


def test_section_vi_family_is_thirty_low_power_astar_cells():
    cells = family(llm=False)
    assert len(cells) == N_SCENARIOS
    centres = []
    for cell in cells:
        assert cell.num_agents == N_AGENTS
        assert cell.destination == DESTINATION
        assert cell.path_algorithm == "astar"
        assert cell.dt == 0.5
        assert len(cell.jamming_zones) == 1
        zone = cell.jamming_zones[0]
        assert zone.obstacle_type == "low_jam"
        assert zone.radius == LOW_JAM_RADIUS_M
        centres.append(zone.center)
    assert len(set(centres)) == N_SCENARIOS
    llm = scenario_for(0, llm=True)
    assert llm.llm_query_interval == 10
    assert llm.blend_w_min == PAPER_W_MIN
    assert llm.blend_w_max == PAPER_W_MAX
    assert llm.discover_true_zone is True
    assert llm.avoid_discovered is False


def test_implied_range_inverts_the_los_budget():
    channel = V2VChannelModel()
    prx = channel.deterministic_received_power((0.0, 0.0, 10.0), (10.0, 0.0, 10.0))
    assert abs(implied_range_m(prx) - 10.0) < 1e-6


def test_tolerance_is_one_sigma_and_not_the_attack_magnitude():
    hat = 10.0
    tol = range_tolerance_m(hat)
    factor = 10 ** (FROZEN_SIGMA_LOS_DB / (10 * FROZEN_N_LOS))
    assert abs(tol - hat * (factor - 1)) < 1e-9
    assert abs(tol - 8.0) > 1.0


def test_common_mode_stays_and_a_close_lie_is_dropped():
    channel = V2VChannelModel()
    true_a = (0.0, 0.0, 10.0)
    true_b = (10.0, 0.0, 10.0)
    prx = channel.deterministic_received_power(true_a, true_b)
    shift = (10.0, 10.0, 0.0)
    reported_range = math.dist(
        (true_a[0] + shift[0], true_a[1] + shift[1], true_a[2] + shift[2]),
        (true_b[0] + shift[0], true_b[1] + shift[1], true_b[2] + shift[2]),
    )
    assert report_consistent(reported_range, prx)
    assert not report_consistent(18.0, prx)
    # 8 m lie at formation spacing is inside the frozen tolerance.
    wide = channel.deterministic_received_power((0.0, 0.0, 10.0), (26.0, 0.0, 10.0))
    assert report_consistent(34.0, wide)


def test_blend_pair_ends_at_five_centimetres_and_the_gate_refuses_it():
    pair = separation_pair()
    assert pair["llm_weight"] == 0.35
    assert pair["end_separation_m"] == 0.05
    assert pair["gate_refuses_blend_step"] is True
    assert pair["gate_admits_zero_velocity"] is True


def test_jam_weight_is_harder_to_traverse_than_free_space():
    """pathfinding3d multiplies step cost by the voxel weight.

    Free space is 1, low jam is 2, high jam is 10. The previous encoding
    stored the inverse, so A* preferred to fly through the jam.
    """
    import numpy as np

    from swarm_squad_ep1.algo.path_planning_3d import PathPlanner3D

    planner = PathPlanner3D(
        bounds_min=[-40, -40, 0],
        bounds_max=[40, 40, 40],
        voxel_size=5.0,
    )
    planner.update_obstacles([(0.0, 0.0, 10.0, 6.0, "low_jam")])
    center = tuple(int(v) for v in planner.world_to_grid(np.array([0.0, 0.0, 10.0])))
    assert planner.grid_matrix[center] == 2
    assert planner.grid_matrix[0, 0, 0] == 1
    planner.update_obstacles([(0.0, 0.0, 10.0, 6.0, "high_jam")])
    assert planner.grid_matrix[center] == 10


def test_seed0_follows_the_planned_skirt_of_the_real_jam():
    """Once the real jam is known and reactive avoidance stays off, seed 0
    flies the A* skirt: path near 180 m and link quality above 0.90.
    """
    from swarm_squad_ep2.research.tvt_campaign import run_controller_cell

    row = run_controller_cell(
        0, llm=False, discover_true_zone=True, avoid_discovered=False
    )
    assert row["reached"] is True
    assert 160.0 <= row["mean_flown_path_m"] <= 220.0
    assert row["avg_jn"] >= 0.90
    assert abs(row["mean_flown_path_m"] - row["planned_path_m"]) < 40.0


def test_seed0_fallback_holds_the_planned_skirt():
    """Fallback on, model off: the path stays on the skirt and the link holds."""
    from swarm_squad_ep2.research.tvt_campaign import run_controller_cell

    row = run_controller_cell(0, llm=True, call_model=False, use_fallback=True)
    assert row["llm_calls"] == 0
    assert row["reached"] is True
    assert row["mean_flown_path_m"] < 220.0
    assert row["avg_jn"] >= 0.90


def test_seed0_path_inflation_splits_into_marker_and_fallback():
    """The long Table V path is two causes, measured on seed 0.

    The discovered-obstacle marker makes the controller fly past 250 m.
    Turning that marker off brings the controller path back under 250 m.
    The blend's extra length is the instant tangent fallback: with the model
    switched off and the fallback left on, the path stays far above the controller.
    """
    from swarm_squad_ep2.research.tvt_campaign import run_controller_cell

    marked = run_controller_cell(
        0, llm=False, discover_true_zone=False, avoid_discovered=True
    )
    assert marked["mean_flown_path_m"] > 250.0
    clear = run_controller_cell(
        0,
        llm=False,
        mark_discovered=False,
        discover_true_zone=False,
        avoid_discovered=True,
    )
    assert clear["mean_flown_path_m"] < 250.0
    assert clear["mean_flown_path_m"] < marked["mean_flown_path_m"]
    fallback = run_controller_cell(
        0,
        llm=True,
        call_model=False,
        use_fallback=True,
        discover_true_zone=False,
        avoid_discovered=True,
    )
    assert fallback["llm_calls"] == 0
    assert fallback["mean_flown_path_m"] > 250.0


def test_contested_cell_has_jam_obstacle_and_insider():
    from swarm_squad_ep2.research.contested import contested_scenario

    cell = contested_scenario(0)
    kinds = [zone.obstacle_type for zone in cell.jamming_zones]
    assert kinds == ["low_jam", "physical"]
    assert cell.crypto_enabled is True
    assert cell.insider_resign is True
    assert cell.discover_true_zone is True
    assert cell.avoid_discovered is False
    spoof = cell.spoofing_zones[0]
    assert spoof.insider_id == "agent3"
    assert spoof.fixed_offset == (8.0, 0.0, 0.0)


def test_restate_stub_matches_the_controller():
    from swarm_squad_ep2.research.contested import WaypointRestate, contested_flight

    controller = contested_flight(0, "controller", max_steps=8)
    restate = contested_flight(
        0, "distributed", reasoner=WaypointRestate(), max_steps=8
    )
    assert restate["mean_flown_path_m"] == controller["mean_flown_path_m"]
    assert restate["true_jn"] == controller["true_jn"]
    assert restate["reached"] == controller["reached"]


def test_thirty_seed_means_keep_the_claim_only_when_the_bar_holds():
    from swarm_squad_ep2.research.contested import contested_means

    rows = []
    for seed in range(30):
        rows.append(
            {
                "arm": "controller",
                "seed": seed,
                "true_jn": 0.62,
                "mean_flown_path_m": 1300.0,
                "sound_failures": 0,
                "reached": False,
            }
        )
        rows.append(
            {
                "arm": "distributed",
                "seed": seed,
                "true_jn": 0.99,
                "mean_flown_path_m": 600.0,
                "sound_failures": 0,
                "reached": True,
            }
        )
    assert contested_means(rows)["claim_kept"] is True
    rows[-1]["sound_failures"] = 1
    assert contested_means(rows)["claim_kept"] is False


def test_paper_step_cap_limits_a_four_metre_move_to_one_metre():
    from swarm_squad_ep2.research.contested import cap_displacement

    capped, dist = cap_displacement((0.0, 0.0, 10.0), (4.0, 0.0, 10.0), 1.0)
    assert dist == 1.0
    assert abs(float(capped[0]) - 1.0) < 1e-9


def test_capped_contested_step_stays_within_one_metre():
    from swarm_squad_ep2.research.contested import contested_flight

    row = contested_flight(0, "controller", max_steps=1, step_cap_m=1.0)
    assert row["max_step_m"] <= 1.0


def test_eight_metre_lie_at_26m_is_inside_the_residual_tolerance():
    from swarm_squad_ep1.algo.v2v_channel import V2VChannelModel
    from swarm_squad_ep2.plane.range_residual import (
        implied_range_m,
        range_tolerance_m,
        report_consistent,
    )

    channel = V2VChannelModel()
    prx = channel.deterministic_received_power((0.0, 0.0, 10.0), (26.0, 0.0, 10.0))
    hat = implied_range_m(prx)
    assert abs(34.0 - hat) <= range_tolerance_m(hat)
    assert report_consistent(34.0, prx) is True


def test_controller_does_not_fly_the_insiders_own_broadcast():
    """GPS is intact. One step must not add the 8 m lie to agent3's plant x."""
    from swarm_squad_ep2.research.contested import contested_flight

    row = contested_flight(0, "controller", max_steps=1)
    start_x = -6.0
    end_x = row["end_positions"]["agent3"][0]
    assert abs((end_x - start_x) - 8.0) > 3.0


def test_suspect_stub_drops_agent3_without_a_sound_failure():
    from swarm_squad_ep2.research.contested import SuspectPeer, contested_flight

    row = contested_flight(
        0, "distributed", reasoner=SuspectPeer("agent3"), max_steps=8
    )
    assert row["insider_dropped_steps"] > 0
    assert row["insider_kept_steps"] == 0
    assert row["sound_failures"] == 0


def test_seed1_does_not_execute_a_command_inside_minimum_separation():
    """Seed 1 piles vehicles inside 0.15 m by step 258. That step must not count."""
    from swarm_squad_ep2.research.contested import SuspectPeer, contested_flight

    row = contested_flight(
        1, "distributed", reasoner=SuspectPeer("agent3"), max_steps=270
    )
    assert row["sound_failures"] == 0
    assert row["insider_dropped_steps"] > 0


def test_recorded_seed0_is_red():
    from swarm_squad_ep2.research.tvt_campaign import seed0_failures

    reasons = seed0_failures(
        {"mean_flown_path_m": 285.718, "avg_jn": 0.5482},
        {"mean_flown_path_m": 1017.617},
    )
    assert any("above 220" in reason for reason in reasons)
    assert any("below 0.90" in reason for reason in reasons)
    assert any("longer" in reason for reason in reasons)


def test_spoof_matrix_hmac_and_residual():
    rows = {(r["spoof_type"], r.get("resign")): r for r in spoof_matrix_rows()}
    phantom = rows[("phantom", True)]
    assert phantom["phantom_accepted"] is False
    outsider = rows[("position_falsification", False)]
    assert "agent2" not in outsider["hmac_accepted"]
    insider = rows[("position_falsification", True)]
    assert "agent2" in insider["hmac_accepted"]
    assert insider["gate_kept_agent2"] is False
    assert insider["reported_agent2"] == [18.0, 0.0, 10.0]
    common = rows[("coordinate", True)]
    assert "agent2" in common["hmac_accepted"]
    assert common["gate_kept_agent2"] is True
    wide = rows[("position_falsification_at_formation_spacing", True)]
    assert wide["gate_kept_agent2"] is True
