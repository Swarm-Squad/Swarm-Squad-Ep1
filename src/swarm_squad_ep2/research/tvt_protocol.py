"""Frozen Section VI protocol for the TVT follow-on.

Source: Sang Xing et al., IEEE TVT, DOI 10.1109/TVT.2026.3718348, Section VI
and Table IV. Numbers below are copied from that paper. Where the paper does
not state a value, the choice is written next to the constant.

The published duration is not ``steps * 0.5``. 3948 steps and 490.5 s are
different ratios from 3173 steps and 438.8 s, so duration there is not this
tree's integration step. The reproduction reports simulated time ``steps * dt``
with ``dt = 0.5`` (the integration step this tree actually flies) and the
mean flown path. It does not report wall-clock time as mission duration.
"""

from __future__ import annotations

from swarm_squad_ep1.research.scenarios import JammingZoneSpec, Scenario

N_AGENTS = 7
N_SCENARIOS = 30
DESTINATION = (35.0, 150.0, 30.0)
DT_S = 0.5
SUCCESS_RADIUS_M = 3.0
# Published no-LLM mean is 3948 steps. The cap sits above that.
MAX_STEPS = 4500
# Algorithm 2: the supervisor is queried every Δt = 10 simulation steps.
# The live controller also drops a request that arrives inside 2 s of wall
# time. The reproduction clears that limiter so the interval stays Δt.
LLM_QUERY_INTERVAL = 10
# Algorithm 2 blend bounds. The live controller default remains 0.15–0.35.
PAPER_W_MIN = 0.3
PAPER_W_MAX = 0.8
# Section VI-C varies the zone location and does not state a radius.
# Section VI-E's low-power zones are 15–20 m. The frozen radius is the midpoint.
LOW_JAM_RADIUS_M = 18.0
# Table IV: umax = 1.0 m/step. With dt = 0.5 s that is the gate's 2 m/s.
PATH_ALGORITHM = "astar"
FORMATION = "communication_aware"

# Table V, A*, 30 runs.
PUBLISHED_NO_LLM = {
    "duration_s": 490.5,
    "steps": 3948,
    "path_m": 192.37,
    "jn": 0.9725,
}
PUBLISHED_LLM = {
    "duration_s": 438.8,
    "steps": 3173,
    "path_m": 170.10,
    "jn": 0.9761,
}
PUBLISHED_TIME_GAIN = (490.5 - 438.8) / 490.5
PUBLISHED_PATH_GAIN = (192.37 - 170.10) / 192.37

# Pre-registered model. Not read from the environment, so a local override
# cannot change the shot after the fact.
PREREGISTERED_MODEL = "llama3.2:3b-instruct-q4_K_M"
PREREGISTERED_DECISION_PERIOD = 20

# 1-sigma LOS shadow, frozen with the range residual. See range_residual.py.
RANGE_SIGMA_LOS_DB = 3.0
RANGE_N_LOS = 2.0


def _starts() -> list[tuple[float, float, float]]:
    """Seven vehicles at the origin, the formation in Figure 3.

    Spacing is 6 m, the line the headless harness already uses, centred on
    x = 0 at altitude 10 m. Section VI says the swarm starts at the origin,
    not 40 m south of it.
    """
    spacing = 6.0
    x0 = -spacing * (N_AGENTS - 1) / 2.0
    return [(x0 + i * spacing, 0.0, 10.0) for i in range(N_AGENTS)]


def low_power_center(seed: int) -> tuple[float, float, float]:
    """One low-power zone on the start–destination corridor.

    ``seed`` 0..29 spreads the centre from 25% to 65% of the way to the
    destination, with a lateral offset of -12..12 m so the thirty locations
    are not the same point. Deterministic: no extra RNG.
    """
    if not 0 <= seed < N_SCENARIOS:
        raise ValueError(f"seed {seed} is outside 0..{N_SCENARIOS - 1}")
    sx, sy, sz = 0.0, 0.0, 10.0
    dx, dy, dz = DESTINATION
    t = 0.25 + 0.40 * (seed / (N_SCENARIOS - 1))
    cx = sx + t * (dx - sx)
    cy = sy + t * (dy - sy)
    cz = sz + t * (dz - sz)
    # Horizontal unit perpendicular to the corridor.
    vx, vy = dx - sx, dy - sy
    norm = (vx * vx + vy * vy) ** 0.5
    px, py = -vy / norm, vx / norm
    lateral = ((seed % 7) - 3) * 4.0
    return (cx + px * lateral, cy + py * lateral, cz)


def scenario_for(seed: int, *, llm: bool) -> Scenario:
    """One cell of the Section VI-C low-power family."""
    center = low_power_center(seed)
    return Scenario(
        name=f"tvt_low_s{seed}_{'llm' if llm else 'base'}",
        seed=seed,
        num_agents=N_AGENTS,
        destination=DESTINATION,
        agent_init_positions=_starts(),
        jamming_zones=[
            JammingZoneSpec(
                center=center,
                radius=LOW_JAM_RADIUS_M,
                obstacle_type="low_jam",
            )
        ],
        mavlink_enabled=True,
        crypto_enabled=False,
        llm_assistance_enabled=llm,
        llm_query_interval=LLM_QUERY_INTERVAL,
        blend_w_min=PAPER_W_MIN if llm else None,
        blend_w_max=PAPER_W_MAX if llm else None,
        comm_model="v2v",
        path_algorithm=PATH_ALGORITHM,
        formation_type=FORMATION,
        max_steps=MAX_STEPS,
        dt=DT_S,
        success_radius=SUCCESS_RADIUS_M,
        discover_true_zone=True,
        avoid_discovered=False,
    )


def family(llm: bool = False) -> list[Scenario]:
    return [scenario_for(seed, llm=llm) for seed in range(N_SCENARIOS)]
