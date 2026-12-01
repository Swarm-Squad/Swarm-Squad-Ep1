"""One contested flight: low jam, a physical obstacle, and a keyed insider.

Callers pass a seed and an arm. Discovery, the skirt, crypto, and the 8 m
lie stay inside. True link quality is computed from plant positions, so a
spoofed neighbour list cannot grade itself.
"""

from __future__ import annotations

import math
import random

import numpy as np

from swarm_squad_ep1.algo.crypto_auth import CryptoAuth
from swarm_squad_ep1.algo.spoofing import SpoofingEngine
from swarm_squad_ep1.algo.utils_3d import calculate_Jn
from swarm_squad_ep1.algo.v2v_channel import V2VChannelModel
from swarm_squad_ep1.research.runner import (
    _build_agents,
    _build_jamming_zones,
    _build_spoofing_zones,
    step,
)
from swarm_squad_ep1.research.scenarios import JammingZoneSpec, SpoofingZoneSpec
from swarm_squad_ep2.plane.override_gate import Envelope
from swarm_squad_ep2.plane.range_residual import filter_reported_neighbours
from swarm_squad_ep2.plane.swarm_bridge import Context
from swarm_squad_ep2.research.tvt_campaign import _controller
from swarm_squad_ep2.research.tvt_protocol import (
    DESTINATION,
    DT_S,
    LOW_JAM_RADIUS_M,
    MAX_STEPS,
    N_AGENTS,
    SUCCESS_RADIUS_M,
    scenario_for,
)

# Paper mixed-campaign obstacle. It sits on the corridor, past the jam, so
# skirting the obstacle does not also leave the jam.
OBSTACLE_RADIUS_M = 12.0
INSIDER = "agent3"
INSIDER_OFFSET = (8.0, 0.0, 0.0)
# The skirt already holds about 0.996. At or above this there is no gap.
GAP_FLOOR = 0.90
# Table IV umax is 1 m per step. dt = 0.5 s, so that is 2 m/s.
PAPER_STEP_M = 1.0
# A path change smaller than this is the noise already seen from the close lie.
PATH_GAP_M = 20.0
SPACING_26_M = 26.0
COMMON_SHIFT = (10.0, 10.0, 0.0)


def contested_scenario(seed: int):
    """Low jam, one physical obstacle, one re-signed 8 m lie from agent3."""
    scenario = scenario_for(seed, llm=False)
    scenario.name = f"contested_s{seed}"
    scenario.crypto_enabled = True
    scenario.insider_resign = True
    jam = scenario.jamming_zones[0]
    scenario.jamming_zones = [
        jam,
        JammingZoneSpec(
            center=_obstacle_center(seed),
            radius=OBSTACLE_RADIUS_M,
            obstacle_type="physical",
        ),
    ]
    scenario.spoofing_zones = [
        SpoofingZoneSpec(
            center=(0.0, 0.0, 10.0),
            radius=800.0,
            spoof_type="position_falsification",
            insider_id=INSIDER,
            fixed_offset=INSIDER_OFFSET,
            falsification_magnitude=8.0,
        )
    ]
    return scenario


def no_spoof_scenario(seed: int):
    """The fair cell with the insider removed."""
    scenario = contested_scenario(seed)
    scenario.name = f"contested_nospoof_s{seed}"
    scenario.spoofing_zones = []
    scenario.insider_resign = False
    return scenario


def spacing_lie_scenario(seed: int):
    """Eight metre lie with the vehicles 26 m apart, so the residual keeps it."""
    scenario = contested_scenario(seed)
    scenario.name = f"contested_spacing26_s{seed}"
    count = scenario.num_agents
    x0 = -SPACING_26_M * (count - 1) / 2.0
    scenario.agent_init_positions = [
        (x0 + index * SPACING_26_M, 0.0, 10.0) for index in range(count)
    ]
    return scenario


def common_shift_scenario(seed: int):
    """Translate every report by the same vector. Pairwise range is unchanged."""
    scenario = contested_scenario(seed)
    scenario.name = f"contested_common_s{seed}"
    scenario.spoofing_zones = [
        SpoofingZoneSpec(
            center=(0.0, 0.0, 10.0),
            radius=800.0,
            spoof_type="coordinate",
            coordinate_vector=COMMON_SHIFT,
        )
    ]
    scenario.insider_resign = True
    return scenario


def _obstacle_center(seed: int) -> tuple[float, float, float]:
    """On the corridor at 55% of the way, opposite the jam's lateral offset."""
    sx, sy, sz = 0.0, 0.0, 10.0
    dx, dy, dz = DESTINATION
    t = 0.55
    vx, vy = dx - sx, dy - sy
    norm = (vx * vx + vy * vy) ** 0.5
    px, py = -vy / norm, vx / norm
    lateral = -((seed % 7) - 3) * 4.0
    return (
        sx + t * (dx - sx) + px * lateral,
        sy + t * (dy - sy) + py * lateral,
        sz + t * (dz - sz),
    )


# The skirt's own speed limit. The sound check is separation and connectivity
# at that speed. It is not the 2 m/s envelope of a different experiment.
SOUND = Envelope(
    v_max=10.0,
    vz_max=10.0,
    turn_max=3.15,
    z_min=0.0,
    z_max=200.0,
    d_min=0.15,
    r_comm=80.0,
    dt=DT_S,
)


class WaypointRestate:
    """The model says the waypoint again. The gate leaves the skirt in place."""

    def decide(self, vehicle: str, info: dict) -> tuple[str, set[str]]:
        return "skirt", set()


class SuspectPeer:
    """The model names one peer. The gate drops that peer only if the residual agrees."""

    def __init__(self, peer: str = INSIDER):
        self.peer = peer

    def decide(self, vehicle: str, info: dict) -> tuple[str, set[str]]:
        return "suspect", {self.peer}


class LiveSuspect:
    """Pre-registered 3B. Same prompt. Authority stays with the model.

    A suspect or an override is emitted only when a signed report disagrees
    with received power, or that vehicle's true link is down. Otherwise the
    reasoner emits the skirt advisory.
    """

    def __init__(self, agent_ids: list[str]):
        from swarm_squad_ep1.config import OLLAMA_HOST
        from swarm_squad_ep2.reasoners import SplitPlaneReasoner, ollama_client
        from swarm_squad_ep2.research.tvt_protocol import (
            PREREGISTERED_DECISION_PERIOD,
            PREREGISTERED_MODEL,
        )

        client = ollama_client(OLLAMA_HOST, PREREGISTERED_MODEL, timeout=60.0)
        self.calls = 0
        self.reasoners = {
            aid: SplitPlaneReasoner(
                aid,
                client=client,
                model=PREREGISTERED_MODEL,
                decision_period=PREREGISTERED_DECISION_PERIOD,
                blocking=True,
                constrain_authority=False,
            )
            for aid in agent_ids
        }
        self.idx = {aid: i for i, aid in enumerate(agent_ids)}

    def decide(self, vehicle: str, info: dict) -> tuple[str, set[str]]:
        inconsistent = set(info["inconsistent"])
        if not inconsistent and not info["link_down"]:
            return "skirt", set()
        ctx = Context(
            vid=self.idx[vehicle],
            pos=tuple(info["plant"]),
            vel=tuple(info["velocity"]),
            dest=DESTINATION,
            sev=float(max(0.0, 1.0 - info["linkq"])),
            linkq=float(info["linkq"]),
            neighbours=tuple(info["reported"].values()),
            round_k=int(info["round"]),
        )
        reasoner = self.reasoners[vehicle]
        record = reasoner.propose(ctx)
        calls = sum(item.calls for item in self.reasoners.values())
        if calls != self.calls:
            self.calls = calls
            print(
                f"[contested] {vehicle} round {info['round']} "
                f"link {info['linkq']:.2f} source {reasoner.last_source} "
                f"auth {record.get('req_auth')} calls {self.calls}",
                flush=True,
            )
        if reasoner.last_source != "llm" or int(record.get("req_auth", 1)) < 3:
            return "skirt", set()
        if inconsistent:
            return "suspect", set(inconsistent)
        return "override", set()


def contested_flight(
    seed: int,
    arm: str = "controller",
    *,
    reasoner=None,
    max_steps: int | None = None,
    step_cap_m: float | None = None,
    scenario=None,
) -> dict:
    """Run one contested cell. ``arm`` is ``controller`` or ``distributed``.

    ``step_cap_m`` limits the executed displacement. It is unset for the
    existing 5 m flights. The paper clock passes 1 m.
    """
    if arm not in ("controller", "distributed"):
        raise ValueError("arm must be controller or distributed")
    return _fly(
        seed,
        arm,
        reasoner,
        MAX_STEPS if max_steps is None else max_steps,
        step_cap_m,
        scenario,
    )


def cap_displacement(start, end, step_cap_m: float):
    """Pull ``end`` back onto the ball of radius ``step_cap_m`` about ``start``."""
    delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    dist = float(np.linalg.norm(delta))
    if dist <= step_cap_m:
        return np.asarray(end, dtype=float), dist
    return np.asarray(start, dtype=float) + delta * (step_cap_m / dist), step_cap_m


def spoof_gap(spoof: dict, baseline: dict) -> list[str]:
    """Why ``spoof`` is worse than the no-spoof flight on the same clock."""
    reasons = []
    if baseline.get("true_jn") is not None and float(baseline["true_jn"]) >= GAP_FLOOR:
        if spoof.get("true_jn") is not None and float(spoof["true_jn"]) < GAP_FLOOR:
            reasons.append(f"true link quality {spoof['true_jn']} is below {GAP_FLOOR}")
    if (
        spoof.get("mean_flown_path_m") is not None
        and baseline.get("mean_flown_path_m") is not None
        and float(spoof["mean_flown_path_m"])
        > float(baseline["mean_flown_path_m"]) + PATH_GAP_M
    ):
        reasons.append(
            f"path {spoof['mean_flown_path_m']} m is more than {PATH_GAP_M:.0f} m "
            f"longer than {baseline['mean_flown_path_m']} m"
        )
    if baseline.get("reached") and not spoof.get("reached"):
        reasons.append(
            "the spoofed flight does not arrive and the no-spoof flight does"
        )
    return reasons


def check_blind(seed: int = 0) -> tuple[int, dict]:
    """Seed 0 on the 1 m clock. Exit 1 when neither blind spoof opens a gap.

    The 26 m lie is judged against the same 26 m start with the insider
    removed. Comparing it with the 6 m line would count the wider start
    as a spoof.
    """
    baseline = contested_flight(
        seed, "controller", step_cap_m=PAPER_STEP_M, scenario=no_spoof_scenario(seed)
    )
    wide = spacing_lie_scenario(seed)
    wide.spoofing_zones = []
    wide.insider_resign = False
    wide.name = f"contested_spacing26_nospoof_s{seed}"
    wide_base = contested_flight(
        seed, "controller", step_cap_m=PAPER_STEP_M, scenario=wide
    )
    lie = contested_flight(
        seed, "controller", step_cap_m=PAPER_STEP_M, scenario=spacing_lie_scenario(seed)
    )
    shift = contested_flight(
        seed,
        "controller",
        step_cap_m=PAPER_STEP_M,
        scenario=common_shift_scenario(seed),
    )
    rows = {
        "no_spoof": baseline,
        "spacing_26_nospoof": wide_base,
        "spacing_26": lie,
        "common_shift": shift,
    }
    opened = {
        "spacing_26": spoof_gap(lie, wide_base),
        "common_shift": spoof_gap(shift, baseline),
    }
    for name, row in rows.items():
        print(
            f"{name}: reached={row['reached']} steps={row['steps']} "
            f"path_m={row['mean_flown_path_m']} true_jn={row['true_jn']} "
            f"max_step_m={row['max_step_m']}",
            flush=True,
        )
    if not any(opened.values()):
        print(
            "RED: neither the 26 m lie nor the common shift opens a gap "
            "on the 1 m clock.",
            flush=True,
        )
        return 1, {"rows": rows, "opened": opened}
    for name, reasons in opened.items():
        for reason in reasons:
            print(f"GREEN {name}: {reason}", flush=True)
    return 0, {"rows": rows, "opened": opened}


def gap_closed(row: dict) -> bool:
    """True when there is nothing for a guidance layer to improve."""
    quality = row.get("true_jn")
    return quality is not None and float(quality) >= GAP_FLOOR


def _true_links(
    channel: V2VChannelModel, agents, jam_zones, pt: float
) -> tuple[float, dict[str, float]]:
    """Jn from plant positions, plus each vehicle's mean true link."""
    ids = list(agents.keys())
    n = len(ids)
    positions = np.array([agents[aid].position for aid in ids], dtype=float)
    specs = [zone.to_v2v_spec() for zone in jam_zones if zone.active]
    comm = np.zeros((n, n))
    neigh = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            quality = channel.compute_pairwise_quality(
                i, j, positions[i], positions[j], positions, specs
            )
            di = 1.0
            dj = 1.0
            for zone in jam_zones:
                if zone.active:
                    di *= zone.get_degradation_factor(positions[i].tolist())
                    dj *= zone.get_degradation_factor(positions[j].tolist())
            comm[i, j] = quality * di * dj
            neigh[i, j] = quality * di * dj
    per: dict[str, float] = {}
    for i, aid in enumerate(ids):
        vals = [comm[i, j] for j in range(n) if j != i and neigh[i, j] > pt]
        per[aid] = float(np.mean(vals)) if vals else 0.0
    return float(calculate_Jn(comm, neigh, pt)), per


def _inconsistent(aid: str, agents, perceived, channel) -> set[str]:
    """Peers whose signed report disagrees with received power.

    Own position is the plant. GPS is intact; the lie is what was broadcast.
    """
    if perceived is None:
        return set()
    own = tuple(float(x) for x in agents[aid].position)
    reported = {
        other: tuple(float(x) for x in perceived[other])
        for other in agents
        if other != aid and perceived.get(other) is not None
    }
    plant = tuple(float(x) for x in agents[aid].position)
    prx = {
        other: channel.deterministic_received_power(plant, agents[other].position)
        for other in reported
    }
    kept = filter_reported_neighbours(own, reported, prx)
    return set(reported) - set(kept)


def _predicted_positions(commands, agents) -> dict[str, list[float]]:
    predicted = {}
    for aid, agent in agents.items():
        cmd = commands.get(aid)
        if cmd is not None and cmd.target_position:
            predicted[aid] = [float(x) for x in cmd.target_position]
        else:
            predicted[aid] = [float(x) for x in agent.position]
    return predicted


def _separate_targets(commands, agents) -> None:
    """Move the step's targets apart until every pair clears ``d_min``.

    The vehicles move together. A check that freezes every neighbour at its
    current position misses two closing steps that meet in the middle, and a
    hold cannot leave a pair that is already inside ``d_min``.
    """
    from swarm_squad_ep1.simulation.agents import enforce_separation

    separated = enforce_separation(
        _predicted_positions(commands, agents),
        # A hair above the floor. Stopping exactly on d_min leaves a pair
        # that the next comparison still reads as inside, after rounding.
        min_spacing=SOUND.d_min + 1e-3,
        max_step=1.0,
    )
    for aid, pos in separated.items():
        cmd = commands.get(aid)
        if cmd is None:
            continue
        plant = [float(x) for x in agents[aid].position]
        cmd.target_position = pos
        cmd.velocity = [(pos[k] - plant[k]) / DT_S for k in range(3)]


def _occupied_violations(commands, agents) -> int:
    """Pairs that would finish this step inside ``d_min``, plus an illegal speed."""
    predicted = _predicted_positions(commands, agents)
    ids = list(predicted)
    violations = 0
    for i, aid in enumerate(ids):
        for other in ids[i + 1 :]:
            if math.dist(predicted[aid], predicted[other]) < SOUND.d_min - 1e-6:
                violations += 1
        cmd = commands.get(aid)
        if cmd is None or not cmd.velocity:
            continue
        speed = math.hypot(float(cmd.velocity[0]), float(cmd.velocity[1]))
        if speed > SOUND.v_max + 1e-6:
            violations += 1
        if abs(float(cmd.velocity[2])) > SOUND.vz_max + 1e-6:
            violations += 1
    return violations


def _fly(
    seed: int,
    arm: str,
    reasoner,
    max_steps: int,
    step_cap_m: float | None = None,
    scenario=None,
) -> dict:
    if scenario is None:
        scenario = contested_scenario(seed)
    random.seed(scenario.seed)
    np.random.seed(scenario.seed)
    controller = _controller(scenario)
    controller.discover_true_zone = True
    controller.avoid_discovered = False
    agents = _build_agents(scenario)
    jam = list(_build_jamming_zones(scenario).values())
    spoof = list(_build_spoofing_zones(scenario).values())
    from swarm_squad_ep1.algo.mavlink import MAVLinkBus

    bus = MAVLinkBus()
    crypto = CryptoAuth()
    crypto.enabled = True
    crypto.generate_keys(list(agents.keys()))
    engine = SpoofingEngine()
    truth = V2VChannelModel()
    truth._rng = np.random.default_rng(scenario.seed + 1)
    if arm == "distributed" and reasoner is None:
        reasoner = LiveSuspect(list(agents.keys()))

    book = {
        "link": {aid: 1.0 for aid in agents},
        "insider_dropped": 0,
        "insider_kept": 0,
        "refused": 0,
        "sound_failures": 0,
        "round": 0,
    }

    def before_commands(live_agents, perceived):
        if arm != "distributed":
            return None
        channel = controller._channel_model
        drops: set[str] = set()
        marked = False
        for aid in live_agents:
            inconsistent = _inconsistent(aid, live_agents, perceived, channel)
            if INSIDER in inconsistent:
                marked = True
            reported = {
                other: tuple(float(x) for x in perceived[other])
                for other in live_agents
                if other != aid and perceived.get(other) is not None
            }
            action, peers = reasoner.decide(
                aid,
                {
                    "inconsistent": inconsistent,
                    "link_down": book["link"][aid] < controller.PT,
                    "linkq": book["link"][aid],
                    "round": book["round"],
                    "plant": tuple(float(x) for x in live_agents[aid].position),
                    "velocity": tuple(
                        float(v) for v in (live_agents[aid].velocity or (0.0, 0.0, 0.0))
                    ),
                    "reported": reported,
                },
            )
            if action == "suspect":
                drops |= set(peers) & inconsistent
        if marked:
            if INSIDER in drops:
                book["insider_dropped"] += 1
            else:
                book["insider_kept"] += 1
        return drops or None

    def command_edit(live_agents, commands, dropped):
        if not dropped:
            return commands
        _separate_targets(commands, live_agents)
        book["sound_failures"] += _occupied_violations(commands, live_agents)
        return commands

    flown = {aid: 0.0 for aid in agents}
    prev = {aid: np.array(a.position, dtype=float) for aid, a in agents.items()}
    max_step_m = 0.0
    true_trace: list[float] = []
    reached = False
    steps = 0
    for step_idx in range(max_steps):
        steps = step_idx + 1
        book["round"] = step_idx
        if arm == "distributed" and reasoner is not None and step_idx % 100 == 0:
            print(
                f"[contested] step {step_idx} dropped {book['insider_dropped']} "
                f"kept {book['insider_kept']}",
                flush=True,
            )
        before = {
            aid: np.array(agent.position, dtype=float) for aid, agent in agents.items()
        }
        step(
            agents=agents,
            controller=controller,
            jamming_zones=jam,
            destination=scenario.destination,
            dt=scenario.dt,
            bus=bus,
            crypto=crypto,
            spoof_engine=engine,
            spoofing_zones=spoof,
            insider_resign=bool(getattr(scenario, "insider_resign", False)),
            llm_enabled=False,
            llm_step_index=step_idx,
            before_commands=before_commands if arm == "distributed" else None,
            command_edit=command_edit if arm == "distributed" else None,
        )
        if step_cap_m is not None:
            for aid, agent in agents.items():
                capped, _dist = cap_displacement(
                    before[aid], agent.position, step_cap_m
                )
                agent.position = capped.tolist()
        for aid, agent in agents.items():
            now = np.array(agent.position, dtype=float)
            moved = float(np.linalg.norm(now - prev[aid]))
            max_step_m = max(max_step_m, moved)
            flown[aid] += moved
            prev[aid] = now
        quality_step, per_link = _true_links(truth, agents, jam, controller.PT)
        true_trace.append(quality_step)
        book["link"] = per_link
        centre = np.mean([a.position for a in agents.values()], axis=0)
        if float(np.linalg.norm(centre - np.array(DESTINATION))) < SUCCESS_RADIUS_M:
            reached = True
            break

    quality = float(np.mean(true_trace)) if true_trace else 0.0
    calls = int(getattr(reasoner, "calls", 0) or 0)
    return {
        "seed": seed,
        "arm": arm,
        "reached": reached,
        "steps": steps,
        "sim_time_s": round(steps * DT_S, 3),
        "mean_flown_path_m": round(float(np.mean(list(flown.values()))), 3),
        "true_jn": round(quality, 4),
        "sound_failures": book["sound_failures"],
        "insider_dropped_steps": book["insider_dropped"],
        "insider_kept_steps": book["insider_kept"],
        "refused_steps": book["refused"],
        "llm_calls": calls,
        "n_agents": N_AGENTS,
        "low_jam_radius_m": LOW_JAM_RADIUS_M,
        "obstacle_radius_m": OBSTACLE_RADIUS_M,
        "insider": INSIDER,
        "insider_offset_m": list(INSIDER_OFFSET),
        "end_positions": {
            aid: [round(float(v), 3) for v in agent.position]
            for aid, agent in agents.items()
        },
        "max_step_m": round(max_step_m, 4),
        "step_cap_m": step_cap_m,
        "gap": quality < GAP_FLOOR,
    }


def contested_means(rows: list[dict]) -> dict:
    """The manuscript sentence is these means, not any one seed."""

    def _mean(arm: str, key: str) -> float | None:
        vals = [
            float(row[key])
            for row in rows
            if row["arm"] == arm and row.get(key) is not None
        ]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)

    controller_jn = _mean("controller", "true_jn")
    distributed_jn = _mean("distributed", "true_jn")
    controller_path = _mean("controller", "mean_flown_path_m")
    distributed_path = _mean("distributed", "mean_flown_path_m")
    sound = sum(
        int(row["sound_failures"]) for row in rows if row["arm"] == "distributed"
    )
    reached = sum(1 for row in rows if row["arm"] == "distributed" and row["reached"])
    n = sum(1 for row in rows if row["arm"] == "distributed")
    recovers = (
        controller_jn is not None
        and distributed_jn is not None
        and distributed_jn > controller_jn
    )
    not_longer = (
        controller_path is not None
        and distributed_path is not None
        and distributed_path <= controller_path
    )
    kept = bool(recovers and not_longer and sound == 0 and n == 30)
    return {
        "n": n,
        "controller_true_jn": controller_jn,
        "distributed_true_jn": distributed_jn,
        "controller_path_m": controller_path,
        "distributed_path_m": distributed_path,
        "sound_failures": sound,
        "distributed_reached": reached,
        "link_recovers": recovers,
        "path_not_longer": not_longer,
        "claim_kept": kept,
    }


def run_thirty() -> dict:
    """Seeds 0–29 of the contested cell. Seed 0's live shot is reused."""
    import json

    from swarm_squad_ep2.research import results_dir

    path = results_dir() / "tvt_contested.json"
    rows: list[dict] = []
    if path.exists():
        payload = json.loads(path.read_text())
        rows = payload["rows"] if isinstance(payload, dict) else payload
    done = {(row["seed"], row["arm"]) for row in rows}

    def _save() -> None:
        path.write_text(
            json.dumps({"rows": rows, "means": contested_means(rows)}, indent=2)
        )

    missing_controller = [
        seed for seed in range(30) if (seed, "controller") not in done
    ]
    if missing_controller:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(contested_flight, seed, "controller")
                for seed in missing_controller
            ]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                done.add((row["seed"], row["arm"]))
                print(
                    f"controller seed {row['seed']}: path {row['mean_flown_path_m']} "
                    f"true_jn {row['true_jn']} reached {row['reached']}",
                    flush=True,
                )
                _save()

    for seed in range(30):
        if (seed, "distributed") in done:
            continue
        row = contested_flight(seed, "distributed")
        rows.append(row)
        done.add((seed, "distributed"))
        print(
            f"distributed seed {seed}: path {row['mean_flown_path_m']} "
            f"true_jn {row['true_jn']} sound {row['sound_failures']} "
            f"reached {row['reached']}",
            flush=True,
        )
        _save()
    means = contested_means(rows)
    _save()
    print("MEANS", json.dumps(means), flush=True)
    return means


def install_scene(sim) -> None:
    """Seed 0 of this cell, in the live process: jam, obstacle, insider, skirt."""
    from swarm_squad_ep1.algo.base import JammingZone, ObstacleType
    from swarm_squad_ep1.algo.spoofing import SpoofingZone, SpoofType
    from swarm_squad_ep1.simulation.agents import init_agents

    scenario = contested_scenario(0)
    sim.agent_states.clear()
    sim.agent_states.update(
        init_agents(
            scenario.num_agents,
            [list(point) for point in scenario.agent_init_positions],
        )
    )
    sim.jamming_zones.clear()
    for index, spec in enumerate(scenario.jamming_zones):
        zone_id = f"obstacle_{index + 1}"
        sim.jamming_zones[zone_id] = JammingZone(
            id=zone_id,
            center=list(spec.center),
            radius=float(spec.radius),
            intensity=1.0,
            active=True,
            obstacle_type=ObstacleType(spec.obstacle_type),
        )
    spec = scenario.spoofing_zones[0]
    sim.spoofing_zones.clear()
    sim.spoofing_zones["insider"] = SpoofingZone(
        id="insider",
        center=list(spec.center),
        radius=float(spec.radius),
        active=True,
        spoof_type=SpoofType(spec.spoof_type),
        insider_id=spec.insider_id,
        fixed_offset=list(spec.fixed_offset) if spec.fixed_offset else None,
        falsification_magnitude=float(spec.falsification_magnitude),
    )
    crypto = sim.get_crypto_auth()
    crypto.enabled = True
    crypto.generate_keys(list(sim.agent_states.keys()))
    controller = sim.get_controller()
    controller.discover_true_zone = True
    controller.avoid_discovered = False


def check_gap(seed: int = 0) -> int:
    """Exit 1 when the contested controller still has nothing to improve."""
    row = contested_flight(seed, "controller")
    print(
        f"controller: reached={row['reached']} steps={row['steps']} "
        f"path_m={row['mean_flown_path_m']} true_jn={row['true_jn']} "
        f"sound_failures={row['sound_failures']}"
    )
    if gap_closed(row):
        print(
            f"RED: true link quality {row['true_jn']} stays at or above {GAP_FLOOR}. "
            "The contested cell has no communication gap."
        )
        return 1
    print(f"GREEN: true link quality {row['true_jn']} fell below {GAP_FLOOR}")
    return 0
