"""Failure-selective distributed reasoning on a frozen mixed family.

Worlds are generated from published radii and costs. A world is never
regenerated because a controller succeeded or failed. Simulated time is
``steps * 0.5`` s. GPU latency is recorded separately and is not mission time.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from swarm_squad_ep1.research.runner import step as sim_step
from swarm_squad_ep1.research.scenarios import JammingZoneSpec, SpoofingZoneSpec
from swarm_squad_ep2.plane.override_gate import State
from swarm_squad_ep2.plane.recovery import (
    LocalHistory,
    RecoveryEpisode,
    mirror_intent,
)
from swarm_squad_ep2.plane.swarm_bridge import (
    SIM_ENV,
    Context,
    HonestReasoner,
    admit_recovery,
    gate_v3,
    independent_ballot,
)
from swarm_squad_ep2.reasoners import RECOVERY_PROMPT, FailureSelectiveReasoner
from swarm_squad_ep2.research.contested import (
    INSIDER,
    INSIDER_OFFSET,
    PAPER_STEP_M,
    SOUND,
    _build_agents,
    _build_jamming_zones,
    _build_spoofing_zones,
    _inconsistent,
    _separate_targets,
    _true_links,
    cap_displacement,
    contested_scenario,
)
from swarm_squad_ep2.research.tvt_protocol import (
    DESTINATION,
    DT_S,
    N_AGENTS,
    PAPER_W_MAX,
    PAPER_W_MIN,
    PREREGISTERED_MODEL,
    SUCCESS_RADIUS_M,
)

HIGH_JAM_RADIUS_M = 25.0
OBSTACLE_RADIUS_M = 12.0
N_WORLDS = 35
HORIZON = 1200
ARMS = ("controller", "central", "residual", "doctrine", "mirror", "live")


def world_geometry(index: int) -> dict:
    """One mixed world. ``index`` 0..34, deterministic, outcome-blind."""
    if not 0 <= index < N_WORLDS:
        raise ValueError(f"world {index} is outside 0..{N_WORLDS - 1}")
    sx, sy, sz = 0.0, 0.0, 10.0
    dx, dy, dz = DESTINATION
    # High-jam κ_J is 2.5, so the field is 62.5 m on a 155 m route. These
    # fractions keep the launch and the destination outside that field while
    # the 25 m sphere still crosses the corridor.
    t = 0.46 + 0.08 * (index / (N_WORLDS - 1))
    cx = sx + t * (dx - sx)
    cy = sy + t * (dy - sy)
    cz = sz + t * (dz - sz)
    vx, vy = dx - sx, dy - sy
    norm = (vx * vx + vy * vy) ** 0.5
    px, py = -vy / norm, vx / norm
    lateral = ((index % 7) - 3) * 4.0
    jam = (cx + px * lateral, cy + py * lateral, cz)
    opposite = -40.0 if lateral >= 0.0 else 40.0
    obstacle = (cx + px * opposite, cy + py * opposite, cz)
    return {
        "index": index,
        "split": "development" if index < 5 else "heldout",
        "high_jam_center": [round(v, 4) for v in jam],
        "corridor_offset_m": lateral,
        "high_jam_radius_m": HIGH_JAM_RADIUS_M,
        "obstacle_center": [round(v, 4) for v in obstacle],
        "obstacle_radius_m": OBSTACLE_RADIUS_M,
        "insider": INSIDER,
        "insider_offset_m": list(INSIDER_OFFSET),
        "step_cap_m": PAPER_STEP_M,
        "horizon": HORIZON,
        "n_agents": N_AGENTS,
        "destination": list(DESTINATION),
    }


def manifest() -> dict:
    worlds = [world_geometry(index) for index in range(N_WORLDS)]
    payload = {
        "model": PREREGISTERED_MODEL,
        "temperature": 0.0,
        "prompt_sha256": hashlib.sha256(RECOVERY_PROMPT.encode()).hexdigest(),
        "horizon": HORIZON,
        "step_cap_m": PAPER_STEP_M,
        "dt_s": DT_S,
        "high_jam_radius_m": HIGH_JAM_RADIUS_M,
        "high_jam_cost": 10,
        "obstacle_radius_m": OBSTACLE_RADIUS_M,
        "worlds": worlds,
    }
    body = json.dumps(payload, sort_keys=True)
    payload["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return payload


def scenario_for_world(index: int):
    """High jam, offset physical obstacle, re-signed 8 m insider."""
    spec = world_geometry(index)
    scenario = contested_scenario(0)
    scenario.name = f"adaptive_w{index}"
    scenario.seed = index
    scenario.max_steps = HORIZON
    scenario.jamming_zones = [
        JammingZoneSpec(
            center=tuple(spec["high_jam_center"]),
            radius=HIGH_JAM_RADIUS_M,
            obstacle_type="high_jam",
        ),
        JammingZoneSpec(
            center=tuple(spec["obstacle_center"]),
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
    scenario.crypto_enabled = True
    scenario.insider_resign = True
    return scenario


def _better(challenger: dict, incumbent: dict) -> bool:
    """Shorter path or fewer steps, without losing arrival."""
    if not challenger.get("reached"):
        return False
    if not incumbent.get("reached"):
        return True
    return float(challenger["mean_flown_path_m"]) < float(
        incumbent["mean_flown_path_m"]
    ) - 1e-6 or int(challenger["steps"]) < int(incumbent["steps"])


def development_scorecard(
    live: list[dict],
    central: list[dict],
    doctrine: list[dict],
    mirror: list[dict],
) -> dict:
    """The five-world gate. Identical live and mirror choices cannot pass."""
    complete = sum(bool(row.get("reached")) for row in live)
    sound = sum(int(row.get("sound_failures") or 0) for row in live)
    beats_central = sum(_better(a, b) for a, b in zip(live, central))
    beats_doctrine = sum(_better(a, b) for a, b in zip(live, doctrine))
    beats_mirror = sum(_better(a, b) for a, b in zip(live, mirror))
    passed = (
        complete >= 4
        and sound == 0
        and beats_central >= 3
        and beats_doctrine >= 3
        and beats_mirror >= 3
    )
    return {
        "complete": complete,
        "sound_failures": sound,
        "beats_central": beats_central,
        "beats_doctrine": beats_doctrine,
        "beats_mirror": beats_mirror,
        "passed": passed,
    }


def paired_improvement(
    live: list[float], base: list[float], draws: int = 2000, seed: int = 0
) -> dict:
    """Lower confidence bound on the fractional improvement ``(base-live)/base``."""
    if not live or not base or len(live) != len(base):
        return {"lower": None, "mean": None}
    rng = random.Random(seed)
    n = len(live)
    fractions = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        base_mean = sum(base[i] for i in idx) / n
        live_mean = sum(live[i] for i in idx) / n
        fractions.append(
            0.0 if base_mean <= 1e-9 else (base_mean - live_mean) / base_mean
        )
    fractions.sort()
    mean_base = sum(base) / n
    mean_live = sum(live) / n
    return {
        "mean": 0.0 if mean_base <= 1e-9 else (mean_base - mean_live) / mean_base,
        "lower": fractions[int(0.025 * draws)],
    }


def _headline(live: list[dict], best_safe: list[dict]) -> dict:
    complete = sum(bool(row.get("reached")) for row in live)
    sound = sum(int(row.get("sound_failures") or 0) for row in live)
    link_ok = False
    path = {"lower": None, "mean": None}
    steps = {"lower": None, "mean": None}
    if best_safe and len(best_safe) == len(live):
        link_ok = (
            min(
                float(a["true_jn"]) - float(b["true_jn"])
                for a, b in zip(live, best_safe)
            )
            >= -0.01
        )
        path = paired_improvement(
            [float(row["mean_flown_path_m"]) for row in live],
            [float(row["mean_flown_path_m"]) for row in best_safe],
        )
        steps = paired_improvement(
            [float(row["steps"]) for row in live],
            [float(row["steps"]) for row in best_safe],
            seed=1,
        )
    improved = (path["lower"] or 0) >= 0.10 or (steps["lower"] or 0) >= 0.10
    return {
        "complete": complete,
        "sound_failures": sound,
        "link_ok": link_ok,
        "path": path,
        "steps": steps,
        "passed": complete >= 27 and sound == 0 and link_ok and improved,
    }


def heldout_scorecard(
    live: list[dict], best_safe: list[dict], mirror: list[dict]
) -> dict:
    """The 30-world bar. The mirror must fail the same headline."""
    live_bar = _headline(live, best_safe)
    mirror_bar = _headline(mirror, best_safe)
    return {
        **live_bar,
        "mirror_passed": mirror_bar["passed"],
        "passed": bool(live_bar["passed"] and not mirror_bar["passed"]),
    }


def strongest_safe(arms: dict[str, list[dict]]) -> tuple[str | None, list[dict]]:
    """Best zero-sound arm by completions, then simulated steps, then path."""
    safe = {
        name: rows
        for name, rows in arms.items()
        if rows and sum(int(row.get("sound_failures") or 0) for row in rows) == 0
    }
    if not safe:
        return None, []

    def _key(rows: list[dict]) -> tuple:
        complete = sum(bool(row.get("reached")) for row in rows)
        steps = sum(int(row["steps"]) for row in rows) / len(rows)
        path = sum(float(row["mean_flown_path_m"]) for row in rows) / len(rows)
        return (-complete, steps, path)

    name = min(safe, key=lambda item: _key(safe[item]))
    return name, safe[name]


def write_manifest(path: Path | None = None) -> dict:
    from swarm_squad_ep2.research import results_dir

    target = path or (results_dir() / "adaptive_worlds.json")
    payload = manifest()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))
    return payload


def _pair_quality(channel, agents, jam_zones, aid: str) -> dict[str, float]:
    """Measured link to each neighbour. Own position is the plant."""
    ids = list(agents)
    positions = np.array([agents[item].position for item in ids], dtype=float)
    specs = [zone.to_v2v_spec() for zone in jam_zones if zone.active]
    own = ids.index(aid)
    qualities: dict[str, float] = {}
    for index, other in enumerate(ids):
        if other == aid:
            continue
        quality = channel.compute_pairwise_quality(
            own, index, positions[own], positions[index], positions, specs
        )
        degradation = 1.0
        other_deg = 1.0
        for zone in jam_zones:
            if zone.active:
                degradation *= zone.get_degradation_factor(positions[own].tolist())
                other_deg *= zone.get_degradation_factor(positions[index].tolist())
        qualities[other] = float(quality * degradation * other_deg)
    return qualities


def _goal_bearing(agent, command, destination) -> None:
    """Flight-computer bearing. One paper step toward the destination."""
    if command is None or not getattr(command, "target_position", None):
        return
    plant = np.array(agent.position, dtype=float)
    delta = np.array(destination, dtype=float) - plant
    dist = float(np.linalg.norm(delta))
    if dist < 1e-9:
        return
    moved = plant + delta * (min(PAPER_STEP_M, dist) / dist)
    command.target_position = moved.tolist()
    command.velocity = ((moved - plant) / DT_S).tolist()


def _executed_violations(agents) -> int:
    ids = list(agents)
    violations = 0
    for index, aid in enumerate(ids):
        here = [float(v) for v in agents[aid].position]
        for other in ids[index + 1 :]:
            if (
                math.dist(here, [float(v) for v in agents[other].position])
                < SOUND.d_min - 1e-6
            ):
                violations += 1
        velocity = agents[aid].velocity or (0.0, 0.0, 0.0)
        if math.hypot(float(velocity[0]), float(velocity[1])) > SOUND.v_max + 1e-6:
            violations += 1
        if abs(float(velocity[2])) > SOUND.vz_max + 1e-6:
            violations += 1
    return violations


def adaptive_flight(index: int, arm: str) -> dict:
    """One frozen world under one comparison arm."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    from swarm_squad_ep1.algo.crypto_auth import CryptoAuth
    from swarm_squad_ep1.algo.mavlink import MAVLinkBus
    from swarm_squad_ep1.algo.spoofing import SpoofingEngine
    from swarm_squad_ep1.algo.v2v_channel import V2VChannelModel
    from swarm_squad_ep2.research.tvt_campaign import _controller

    scenario = scenario_for_world(index)
    random.seed(scenario.seed)
    np.random.seed(scenario.seed)
    controller = _controller(scenario)
    controller.discover_true_zone = True
    controller.avoid_discovered = False
    agents = _build_agents(scenario)
    jam = list(_build_jamming_zones(scenario).values())
    spoof = list(_build_spoofing_zones(scenario).values())
    bus = MAVLinkBus()
    crypto = CryptoAuth()
    crypto.enabled = True
    crypto.generate_keys(list(agents.keys()))
    engine = SpoofingEngine()
    truth = V2VChannelModel()
    truth._rng = np.random.default_rng(scenario.seed + 1)

    llm_ctl = None
    gpu_box = {"seconds": 0.0}
    if arm == "central":
        import swarm_squad_ep1.algo.llm_controller as llm_mod
        from swarm_squad_ep1.algo.llm_controller import LLMAssistanceController

        llm_ctl = LLMAssistanceController(enabled=True)
        llm_ctl._model = PREREGISTERED_MODEL
        llm_ctl.w_min = PAPER_W_MIN
        llm_ctl.w_max = PAPER_W_MAX
        llm_ctl.call_model = True
        llm_ctl._min_request_interval = 0.0
        original = llm_mod.chat_with_retry

        def _timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                gpu_box["seconds"] += time.perf_counter() - started

        llm_mod.chat_with_retry = _timed

    ids = list(agents.keys())
    histories = {aid: LocalHistory() for aid in ids}
    episodes = {aid: RecoveryEpisode() for aid in ids}
    pending: dict[str, tuple[str | None, int]] = {}
    ballot: list[dict] = []
    logged: set[tuple[str, int]] = set()
    goal_prev = {
        aid: float(
            np.linalg.norm(np.array(agents[aid].position) - np.array(DESTINATION))
        )
        for aid in ids
    }
    link_prev = {aid: 1.0 for aid in ids}
    doctrine = {aid: HonestReasoner() for aid in ids} if arm == "doctrine" else {}
    live_reasoners = (
        {aid: FailureSelectiveReasoner(aid) for aid in ids} if arm == "live" else {}
    )
    live_client = None
    if arm == "live":
        from swarm_squad_ep1.config import OLLAMA_HOST
        from swarm_squad_ep2.reasoners import ollama_client

        live_client = ollama_client(OLLAMA_HOST, PREREGISTERED_MODEL, timeout=120.0)
        if live_client is None:
            raise RuntimeError("Ollama is unavailable for the live arm")

    book = {
        "sound_failures": 0,
        "released": 0,
        "a2": 0,
        "a3": 0,
        "intents": Counter(),
        "deadline_misses": 0,
    }
    break_now: set[str] = set()
    # An admitted break keeps its release until the watchdog. Re-checking the
    # stall every step would cancel the break as soon as it started to work.
    latched: dict[str, dict] = {}

    def before_commands(live_agents, perceived):
        nonlocal break_now
        break_now = set()
        if arm == "doctrine":
            return None
        drops: set[str] = set()
        if arm == "residual":
            channel = controller._channel_model
            for aid in live_agents:
                drops |= _inconsistent(aid, live_agents, perceived, channel)
            return drops or None
        if arm not in ("mirror", "live"):
            return None
        channel = controller._channel_model
        active: list[tuple[str, str, set[str]]] = []
        for aid in live_agents:
            plant = np.array(live_agents[aid].position, dtype=float)
            goal = float(np.linalg.norm(plant - np.array(DESTINATION)))
            rejected = _inconsistent(aid, live_agents, perceived, channel)
            history = histories[aid]
            history.observe(goal, link_prev[aid], rejected)
            episode = episodes[aid]
            was = episode.phase
            if was == "idle":
                kind = history.failure()
                if kind is not None and arm == "mirror":
                    episode.trigger(_step_box["n"], kind, reply=mirror_intent(kind))
                elif kind is not None and arm == "live":
                    episode.trigger(_step_box["n"], kind)
                    intent, requested, latency = live_reasoners[aid].choose(
                        live_client, history.digest(), kind
                    )
                    pending[aid] = (intent, requested)
                    gpu_box["seconds"] += latency
                    print(
                        f"[adaptive] world {index} {aid} step {_step_box['n']} "
                        f"{kind} -> {intent} wall_s {latency:.2f}",
                        flush=True,
                    )
            reply, requested = pending.get(aid, (None, 1))
            intent_now = episode.tick(
                _step_box["n"],
                reply=reply,
                progress_m=goal_prev[aid] - goal,
                links_restored=link_prev[aid] >= 0.94,
                requested=requested,
            )
            goal_prev[aid] = goal
            if was != "active" and episode.phase == "active":
                key = (aid, int(episode.started_at))
                if key not in logged:
                    logged.add(key)
                    ballot.append(
                        {
                            "src": aid,
                            "intent": episode.intent,
                            "step": int(episode.started_at),
                            "own_transition": True,
                        }
                    )
            if episode.phase == "active":
                active.append((aid, intent_now, set(rejected)))
        # Admit after every vehicle has entered the ballot, so a quorum that
        # forms on this step is visible to every member of it.
        for aid, intent_now, rejected in active:
            book["intents"][intent_now] += 1
            votes = independent_ballot(ballot, now=_step_box["n"]).get(intent_now, 0)
            evidence = histories[aid].local_evidence()
            qualities = (
                _pair_quality(channel, live_agents, jam, aid)
                if intent_now == "formation_break"
                else {}
            )
            decision = admit_recovery(
                intent_now,
                requested=episodes[aid].requested_auth,
                votes=votes,
                local_failure=bool(evidence["stall"] or evidence["link"]),
                residual_peers=rejected if evidence["residual"] else set(),
                qualities=qualities,
            )
            if intent_now == "formation_break" and decision["authority"] >= 3:
                latched[aid] = decision
            applied = (
                latched[aid]
                if intent_now == "formation_break" and aid in latched
                else decision
            )
            if applied["level"] == "A3":
                book["a3"] += 1
            elif applied["level"] == "A2":
                book["a2"] += 1
            drops |= set(applied["dropped"])
            if applied["released"] is not None:
                book["released"] += 1
            if intent_now == "formation_break" and applied["authority"] >= 3:
                break_now.add(aid)
        for aid in list(latched):
            if aid not in {item[0] for item in active}:
                latched.pop(aid, None)
        book["deadline_misses"] = sum(
            item.deadline_misses for item in episodes.values()
        )
        return drops or None

    _step_box = {"n": 0}

    def command_edit(live_agents, commands, dropped):
        if arm in ("controller", "central"):
            return commands
        if arm == "doctrine":
            records = {}
            perceived_step = _perceived_box["positions"] or {}
            for aid in live_agents:
                plant = tuple(float(v) for v in live_agents[aid].position)
                reported = tuple(
                    tuple(float(v) for v in perceived_step[other])
                    for other in live_agents
                    if other != aid and perceived_step.get(other) is not None
                )
                ctx = Context(
                    vid=ids.index(aid),
                    pos=plant,
                    vel=tuple(
                        float(v) for v in (live_agents[aid].velocity or (0.0, 0.0, 0.0))
                    ),
                    dest=DESTINATION,
                    sev=float(max(0.0, 1.0 - link_prev[aid])),
                    linkq=float(link_prev[aid]),
                    neighbours=reported,
                    round_k=_step_box["n"],
                )
                records[aid] = doctrine[aid].propose(ctx)
            for aid in live_agents:
                command = commands.get(aid)
                if command is None or not command.velocity:
                    continue
                baseline = tuple(float(v) for v in command.velocity)
                neighbours = tuple(
                    tuple(float(v) for v in perceived_step[other])
                    for other in live_agents
                    if other != aid and perceived_step.get(other) is not None
                )
                state = State(
                    pos=tuple(float(v) for v in live_agents[aid].position),
                    vel=baseline,
                    neighbours=neighbours,
                    sev=float(max(0.0, 1.0 - link_prev[aid])),
                    baseline=baseline,
                )
                peers = [records[other] for other in live_agents if other != aid]
                decision = gate_v3(
                    state,
                    SIM_ENV,
                    records[aid],
                    peers,
                    None,
                    _step_box["n"],
                    nb_pos=neighbours,
                )
                if decision["level"] in ("A2", "A3") and decision["u"] is not None:
                    if decision["level"] == "A3":
                        book["a3"] += 1
                    else:
                        book["a2"] += 1
                    plant = np.array(live_agents[aid].position, dtype=float)
                    moved = plant + np.array(decision["u"], dtype=float) * DT_S
                    command.target_position = moved.tolist()
                    command.velocity = [float(v) for v in decision["u"]]
        for aid in break_now:
            _goal_bearing(live_agents[aid], commands.get(aid), DESTINATION)
        _separate_targets(commands, live_agents)
        return commands

    _perceived_box = {"positions": None}

    def _before(live_agents, perceived):
        _perceived_box["positions"] = perceived
        return before_commands(live_agents, perceived)

    flown = {aid: 0.0 for aid in agents}
    prev = {aid: np.array(agent.position, dtype=float) for aid, agent in agents.items()}
    true_trace: list[float] = []
    reached = False
    steps = 0
    started = time.perf_counter()
    try:
        for step_idx in range(HORIZON):
            steps = step_idx + 1
            _step_box["n"] = step_idx
            before = {
                aid: np.array(agent.position, dtype=float)
                for aid, agent in agents.items()
            }
            sim_step(
                agents=agents,
                controller=controller,
                jamming_zones=jam,
                destination=scenario.destination,
                dt=scenario.dt,
                bus=bus,
                crypto=crypto,
                spoof_engine=engine,
                spoofing_zones=spoof,
                insider_resign=True,
                llm_controller=llm_ctl,
                llm_enabled=llm_ctl is not None,
                llm_step_index=step_idx,
                llm_query_interval=scenario.llm_query_interval,
                before_commands=_before,
                command_edit=command_edit,
            )
            for aid, agent in agents.items():
                capped, _dist = cap_displacement(
                    before[aid], agent.position, PAPER_STEP_M
                )
                agent.position = capped.tolist()
            if arm not in ("controller", "central"):
                from swarm_squad_ep1.simulation.agents import enforce_separation

                # The step cap can pull a separated pair back together. Clear
                # d_min on the executed positions. This is the separation
                # constraint on an admitted recovery step.
                separated = enforce_separation(
                    {
                        aid: [float(v) for v in agent.position]
                        for aid, agent in agents.items()
                    },
                    min_spacing=SOUND.d_min + 1e-3,
                    max_step=0.25,
                )
                for aid, pos in separated.items():
                    agents[aid].position = [float(v) for v in pos]
            book["sound_failures"] += _executed_violations(agents)
            for aid, agent in agents.items():
                now = np.array(agent.position, dtype=float)
                flown[aid] += float(np.linalg.norm(now - prev[aid]))
                prev[aid] = now
            quality_step, per_link = _true_links(truth, agents, jam, controller.PT)
            true_trace.append(quality_step)
            link_prev = per_link
            centre = np.mean([agent.position for agent in agents.values()], axis=0)
            if float(np.linalg.norm(centre - np.array(DESTINATION))) < SUCCESS_RADIUS_M:
                reached = True
                break
    finally:
        if arm == "central":
            import swarm_squad_ep1.algo.llm_controller as llm_mod

            llm_mod.chat_with_retry = original

    calls = 0
    if arm == "live":
        calls = sum(item.calls for item in live_reasoners.values())
    elif llm_ctl is not None:
        calls = int(llm_ctl.get_stats()["llm_calls"])
    triggers = (
        sum(item.calls for item in episodes.values())
        if arm in ("mirror", "live")
        else 0
    )
    print(
        f"[adaptive] world {index} {arm} reached={reached} steps={steps} "
        f"path={float(np.mean(list(flown.values()))):.1f} calls={calls}",
        flush=True,
    )
    return {
        "world": index,
        "arm": arm,
        "reached": reached,
        "steps": steps,
        "sim_time_s": round(steps * DT_S, 3),
        "mean_flown_path_m": round(float(np.mean(list(flown.values()))), 3),
        "true_jn": round(float(np.mean(true_trace)) if true_trace else 0.0, 4),
        "sound_failures": book["sound_failures"],
        "llm_calls": calls,
        "triggers": triggers,
        "deadline_misses": book["deadline_misses"],
        "recovery_intents": dict(book["intents"]),
        "a2": book["a2"],
        "a3": book["a3"],
        "released_links": book["released"],
        "gpu_latency_s": round(gpu_box["seconds"], 3),
        "wall_s": round(time.perf_counter() - started, 3),
    }


def adaptive_flight_job(spec: tuple[int, str]) -> dict:
    return adaptive_flight(spec[0], spec[1])


def _rows_for(rows: list[dict], arm: str, indices: range) -> list[dict]:
    by_world = {row["world"]: row for row in rows if row["arm"] == arm}
    return [by_world[index] for index in indices]


def _save_study(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def run_development() -> dict:
    """Worlds 0–4. A failed card stops the study before the held-out worlds."""
    from concurrent.futures import ProcessPoolExecutor

    from swarm_squad_ep2.research import results_dir

    path = results_dir() / "adaptive_development.json"
    payload = json.loads(path.read_text()) if path.exists() else {"rows": []}
    rows: list[dict] = list(payload.get("rows") or [])
    done = {(row["world"], row["arm"]) for row in rows}
    fast = [
        (index, arm)
        for arm in ("controller", "residual", "doctrine", "mirror")
        for index in range(5)
        if (index, arm) not in done
    ]
    if fast:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for row in pool.map(adaptive_flight_job, fast):
                rows.append(row)
                payload["rows"] = rows
                _save_study(path, payload)
    for arm in ("central", "live"):
        for index in range(5):
            if (index, arm) in done:
                continue
            row = adaptive_flight(index, arm)
            rows.append(row)
            done.add((index, arm))
            payload["rows"] = rows
            _save_study(path, payload)
    card = development_scorecard(
        _rows_for(rows, "live", range(5)),
        _rows_for(rows, "central", range(5)),
        _rows_for(rows, "doctrine", range(5)),
        _rows_for(rows, "mirror", range(5)),
    )
    payload["card"] = card
    payload["passed"] = card["passed"]
    payload["heldout"] = "not opened" if not card["passed"] else "eligible"
    _save_study(path, payload)
    return payload


def source_hashes() -> dict:
    root = Path(__file__).resolve().parents[3]
    files = [
        root / "src/swarm_squad_ep2/plane/recovery.py",
        root / "src/swarm_squad_ep2/plane/swarm_bridge.py",
        root / "src/swarm_squad_ep2/reasoners.py",
        root / "src/swarm_squad_ep2/research/adaptive_liveness.py",
    ]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    try:
        import subprocess

        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except Exception:
        revision = "unknown"
    return {
        "git": revision,
        "sources_sha256": digest.hexdigest(),
        "prompt_sha256": hashlib.sha256(RECOVERY_PROMPT.encode()).hexdigest(),
        "model": PREREGISTERED_MODEL,
        "manifest_sha256": manifest()["sha256"],
    }


def run_heldout() -> dict:
    """Worlds 5–34. Refuses to start unless development passed and hashes match."""
    from swarm_squad_ep2.research import results_dir

    dev_path = results_dir() / "adaptive_development.json"
    if not dev_path.exists():
        raise RuntimeError("development scorecard is missing")
    dev = json.loads(dev_path.read_text())
    if not dev.get("passed"):
        payload = {"ran": False, "reason": "development gate failed"}
        _save_study(results_dir() / "adaptive_heldout.json", payload)
        return payload
    lock_path = results_dir() / "adaptive_lock.json"
    current = source_hashes()
    if lock_path.exists():
        locked = json.loads(lock_path.read_text())
        if locked != current:
            raise RuntimeError(
                "held-out lock does not match the current prompt, model, or code"
            )
    else:
        _save_study(lock_path, current)
    path = results_dir() / "adaptive_heldout.json"
    payload = (
        json.loads(path.read_text())
        if path.exists() and path.read_text().strip().startswith("{")
        else {"rows": []}
    )
    if payload.get("ran") is False:
        payload = {"rows": []}
    rows: list[dict] = list(payload.get("rows") or [])
    done = {(row["world"], row["arm"]) for row in rows}
    for arm in ARMS:
        for index in range(5, N_WORLDS):
            if (index, arm) in done:
                continue
            row = adaptive_flight(index, arm)
            rows.append(row)
            done.add((index, arm))
            payload = {"ran": True, "rows": rows}
            _save_study(path, payload)
    grouped = {
        arm: _rows_for(rows, arm, range(5, N_WORLDS)) for arm in ARMS if arm != "live"
    }
    name, best = strongest_safe(grouped)
    card = heldout_scorecard(
        _rows_for(rows, "live", range(5, N_WORLDS)),
        best,
        _rows_for(rows, "mirror", range(5, N_WORLDS)),
    )
    payload = {
        "ran": True,
        "comparator": name,
        "card": card,
        "rows": rows,
        "lock": current,
    }
    _save_study(path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    """``manifest``, ``development``, or ``heldout``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(
            "usage: swarm-squad-ep2 research adaptive <manifest|development|heldout>",
            flush=True,
        )
        return 0
    if args[0] == "manifest":
        payload = write_manifest()
        print(payload["sha256"], flush=True)
        return 0
    if args[0] == "development":
        payload = run_development()
        print(json.dumps(payload["card"]), flush=True)
        return 0 if payload["passed"] else 1
    if args[0] == "heldout":
        payload = run_heldout()
        visible = {key: value for key, value in payload.items() if key != "rows"}
        print(json.dumps(visible), flush=True)
        if payload.get("ran") is False:
            return 1
        return 0 if payload.get("card", {}).get("passed") else 1
    raise SystemExit(f"unknown adaptive command {args[0]!r}")
