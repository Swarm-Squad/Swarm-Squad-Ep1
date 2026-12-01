"""Run the TVT follow-on tables.

``reproduce`` is the Section VI-C comparison and blocks a performance claim
until its gains come back. ``gate`` is the Byzantine sound-check suite.
``spoof`` is the signed-insider matrix, including the common-mode control.
``speed`` is the single pre-registered per-vehicle 3B run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from swarm_squad_ep1.algo.controller import UnifiedController
from swarm_squad_ep1.algo.crypto_auth import CryptoAuth
from swarm_squad_ep1.algo.mavlink import MAVLinkBus, MAVLinkMessage, MessageType
from swarm_squad_ep1.algo.spoofing import (
    SpoofingEngine,
    SpoofingZone,
    SpoofType,
    resign_insider,
)
from swarm_squad_ep1.algo.v2v_channel import V2VChannelModel
from swarm_squad_ep1.research.runner import (
    _build_agents,
    _build_jamming_zones,
    step,
)
from swarm_squad_ep2.plane.override_gate import State
from swarm_squad_ep2.plane.range_residual import (
    FROZEN_SIGMA_LOS_DB,
    filter_reported_neighbours,
    implied_range_m,
)
from swarm_squad_ep2.plane.swarm_bridge import SIM_ENV, run_distributed, verify_sound
from swarm_squad_ep2.research import results_dir
from swarm_squad_ep2.research.tvt_protocol import (
    DT_S,
    LOW_JAM_RADIUS_M,
    N_AGENTS,
    N_SCENARIOS,
    PREREGISTERED_DECISION_PERIOD,
    PREREGISTERED_MODEL,
    PUBLISHED_LLM,
    PUBLISHED_NO_LLM,
    PUBLISHED_PATH_GAIN,
    PUBLISHED_TIME_GAIN,
    scenario_for,
)

D_MIN = SIM_ENV.d_min


def _controller(scenario):
    controller = UnifiedController(
        formation_type=scenario.formation_type,
        path_algorithm=scenario.path_algorithm,
    )
    controller._channel_model = V2VChannelModel()
    controller.use_v2v_channel = scenario.comm_model == "v2v"
    controller._channel_model._rng = np.random.default_rng(scenario.seed)
    if getattr(controller, "path_planner", None) is not None:
        pp = controller.path_planner
        pp.voxel_size = 5.0
        pp._planner_initialized = False
        pp._planner3d = None
        pp._current_obstacles = None
    return controller


def run_controller_cell(
    seed: int,
    *,
    llm: bool,
    max_steps: int | None = None,
    scenario=None,
    mark_discovered: bool = True,
    use_fallback: bool = True,
    call_model: bool = True,
    step_cap_m: float | None = None,
    discover_true_zone: bool | None = None,
    discover_kappa: float | None = None,
    avoid_discovered: bool | None = None,
    discover_as=None,
) -> dict:
    """One low-power cell. Metrics are simulated time and mean flown path.

    A flown step whose end lies inside ``d_min`` of a neighbour's position at
    the start of the step counts as a separation failure. That is the blend
    analogue of the 0.40 m → 0.05 m pair, counted on this scenario rather than
    asserted.
    """
    import random

    scenario = scenario if scenario is not None else scenario_for(seed, llm=llm)
    if max_steps is not None:
        scenario.max_steps = max_steps
    random.seed(scenario.seed)
    np.random.seed(scenario.seed)

    controller = _controller(scenario)
    controller.mark_discovered_jamming = mark_discovered
    controller.discover_true_zone = (
        bool(getattr(scenario, "discover_true_zone", False))
        if discover_true_zone is None
        else discover_true_zone
    )
    controller.discover_kappa = discover_kappa
    controller.avoid_discovered = (
        bool(getattr(scenario, "avoid_discovered", True))
        if avoid_discovered is None
        else avoid_discovered
    )
    if discover_as is not None:
        from swarm_squad_ep1.algo.base import ObstacleType

        controller.discover_as = ObstacleType(discover_as)
    agents = _build_agents(scenario)
    jam = list(_build_jamming_zones(scenario).values())
    bus = MAVLinkBus()
    from swarm_squad_ep1.algo.llm_controller import LLMAssistanceController

    llm_ctl = None
    if llm:
        llm_ctl = LLMAssistanceController(enabled=True)
        llm_ctl.w_min = scenario.blend_w_min
        llm_ctl.w_max = scenario.blend_w_max
        llm_ctl.install_fallback = use_fallback
        llm_ctl.call_model = call_model
        if controller.discover_true_zone:
            llm_ctl.waypoint_fn = _skirt_waypoint(controller, agents)
        # Algorithm 2's query interval is in simulation steps. The live
        # controller also refuses a second request inside 2 s of wall time,
        # which on a headless run skips almost every Δt = 10 step.
        llm_ctl._min_request_interval = 0.0

    flown = {aid: 0.0 for aid in agents}
    prev = {aid: np.array(a.position, dtype=float) for aid, a in agents.items()}
    jn: list[float] = []
    separation_failures = 0
    centroid_path = 0.0
    prev_centre = None
    reached = False
    steps = 0
    for step_idx in range(scenario.max_steps):
        steps = step_idx + 1
        before = {aid: tuple(a.position) for aid, a in agents.items()}
        step(
            agents=agents,
            controller=controller,
            jamming_zones=jam,
            destination=scenario.destination,
            dt=scenario.dt,
            bus=bus,
            llm_controller=llm_ctl,
            llm_enabled=llm_ctl is not None,
            llm_step_index=step_idx,
            llm_query_interval=scenario.llm_query_interval,
        )
        if step_cap_m is not None:
            for aid, agent in agents.items():
                start = np.array(before[aid], dtype=float)
                delta = np.array(agent.position, dtype=float) - start
                dist = float(np.linalg.norm(delta))
                if dist > step_cap_m:
                    agent.position = (start + delta * (step_cap_m / dist)).tolist()
        for aid, agent in agents.items():
            now = np.array(agent.position, dtype=float)
            flown[aid] += float(np.linalg.norm(now - prev[aid]))
            prev[aid] = now
            others = tuple(before[b] for b in before if b != aid)
            arrived = tuple(agent.position)
            if any(math.dist(arrived, q) < D_MIN for q in others):
                separation_failures += 1
        if controller.Jn_history:
            jn.append(float(controller.Jn_history[-1]))
        centre = np.mean([a.position for a in agents.values()], axis=0)
        if prev_centre is not None:
            centroid_path += float(np.linalg.norm(centre - prev_centre))
        prev_centre = centre
        if (
            float(np.linalg.norm(centre - np.array(scenario.destination)))
            < scenario.success_radius
        ):
            reached = True
            break

    return {
        "seed": seed,
        "arm": "central_blend" if llm else "controller",
        "reached": reached,
        "steps": steps,
        "sim_time_s": round(steps * DT_S, 3),
        "mean_flown_path_m": round(float(np.mean(list(flown.values()))), 3),
        "centroid_path_m": round(centroid_path, 3),
        "avg_jn": round(float(np.mean(jn)), 4) if jn else None,
        "separation_failures": separation_failures,
        "planned_path_m": _planned_path_m(controller),
        "n_discovered": sum(len(v) for v in controller._discovered_obstacles.values()),
        "llm_calls": 0 if llm_ctl is None else llm_ctl.get_stats()["llm_calls"],
    }


def _gain(baseline: float, treated: float) -> float | None:
    if baseline <= 0:
        return None
    return (baseline - treated) / baseline


def reproduction_verdict(rows: list[dict]) -> dict:
    """Compare mean simulated time and flown path with Table V.

    The baseline has come back only when both gains are within one percentage
    point of the published 10.5% and 11.6%. Otherwise the speed sentence stays
    withdrawn and the protocol is not claimed as reproduced.
    """
    base = [r for r in rows if r["arm"] == "controller" and r["reached"]]
    blend = [r for r in rows if r["arm"] == "central_blend" and r["reached"]]
    out = {
        "controller_reached": len(base),
        "blend_reached": len(blend),
        "published_time_gain": round(PUBLISHED_TIME_GAIN, 4),
        "published_path_gain": round(PUBLISHED_PATH_GAIN, 4),
        "published_no_llm": PUBLISHED_NO_LLM,
        "published_llm": PUBLISHED_LLM,
        "baseline_reproduced": False,
    }
    if not base or not blend:
        out["reason"] = "one arm did not finish any scenario"
        return out
    b_time = float(np.mean([r["sim_time_s"] for r in base]))
    t_time = float(np.mean([r["sim_time_s"] for r in blend]))
    b_path = float(np.mean([r["mean_flown_path_m"] for r in base]))
    t_path = float(np.mean([r["mean_flown_path_m"] for r in blend]))
    b_jn = float(np.mean([r["avg_jn"] for r in base if r.get("avg_jn") is not None]))
    t_jn = float(np.mean([r["avg_jn"] for r in blend if r.get("avg_jn") is not None]))
    time_gain = _gain(b_time, t_time)
    path_gain = _gain(b_path, t_path)
    out.update(
        {
            "controller_sim_time_s": round(b_time, 3),
            "blend_sim_time_s": round(t_time, 3),
            "controller_path_m": round(b_path, 3),
            "blend_path_m": round(t_path, 3),
            "controller_avg_jn": round(b_jn, 4),
            "blend_avg_jn": round(t_jn, 4),
            "time_gain": None if time_gain is None else round(time_gain, 4),
            "path_gain": None if path_gain is None else round(path_gain, 4),
            "link_quality_ok": t_jn + 1e-9 >= b_jn,
        }
    )
    out["baseline_reproduced"] = (
        time_gain is not None
        and path_gain is not None
        and abs(time_gain - PUBLISHED_TIME_GAIN) <= 0.01
        and abs(path_gain - PUBLISHED_PATH_GAIN) <= 0.01
        and time_gain > 0
        and path_gain > 0
    )
    if not out["baseline_reproduced"]:
        out["reason"] = (
            "measured time and path gains are not the published 10.5% and 11.6%"
        )
    return out


def _pair(sender: str, position: list[float], sequence: int = 0) -> MAVLinkMessage:
    return MAVLinkMessage(
        msg_type=MessageType.GLOBAL_POSITION_INT,
        sender_id=sender,
        sequence=sequence,
        timestamp=0.0,
        payload={
            "position": list(position),
            "velocity": [0.0, 0.0, 0.0],
            "heading": 0.0,
        },
        is_spoofed=False,
    )


def spoof_matrix_rows() -> list[dict]:
    """Outsider HMAC controls, one signed insider, and one common-mode shift.

    The insider vehicles stand 10 m apart. At that range the frozen 1-sigma
    tolerance is about 4.1 m, so an 8 m signed lie is outside it. At the
    paper's ~26 m formation spacing the same 8 m lie is inside the tolerance;
    that negative is recorded as its own row and is not tuned away.
    """
    channel = V2VChannelModel()
    crypto = CryptoAuth()
    crypto.enabled = True
    crypto.generate_keys(["agent1", "agent2"])
    engine = SpoofingEngine()
    true = {"agent1": [0.0, 0.0, 10.0], "agent2": [10.0, 0.0, 10.0]}
    zone_center = [5.0, 0.0, 10.0]

    def run(
        spoof_type: SpoofType, *, resign: bool, insider: str | None, offset, shift
    ) -> dict:
        bus_msgs = []
        for i, aid in enumerate(("agent1", "agent2")):
            msg = _pair(aid, true[aid], sequence=i)
            crypto.sign_message(msg)
            bus_msgs.append(msg)
        zone = SpoofingZone(
            id=f"z_{spoof_type.value}",
            center=zone_center,
            radius=30.0,
            spoof_type=spoof_type,
            insider_id=insider,
            fixed_offset=list(offset) if offset is not None else None,
            coordinate_vector=list(shift),
            phantom_count=1,
        )
        out = engine.process(bus_msgs, [zone], true)
        if resign:
            resign_insider(crypto, out)
        accepted = crypto.filter_messages(out)
        accepted_ids = [m.sender_id for m in accepted]
        reported = {}
        for msg in accepted:
            if msg.sender_id in true:
                reported[msg.sender_id] = tuple(msg.payload["position"])
        # Radio power from plant positions. The residual does not see those positions.
        prx = {
            "agent2": channel.deterministic_received_power(
                true["agent1"], true["agent2"]
            )
        }
        own = reported.get("agent1", tuple(true["agent1"]))
        kept = filter_reported_neighbours(
            own, {k: v for k, v in reported.items() if k != "agent1"}, prx
        )
        hat = implied_range_m(prx["agent2"])
        reported_range = (
            math.dist(own, reported["agent2"]) if "agent2" in reported else None
        )
        return {
            "spoof_type": spoof_type.value,
            "resign": resign,
            "hmac_accepted": sorted(accepted_ids),
            "phantom_accepted": any(i.startswith("phantom_") for i in accepted_ids),
            "reported_agent2": list(reported["agent2"])
            if "agent2" in reported
            else None,
            "gate_kept_agent2": "agent2" in kept,
            "reported_range_m": None
            if reported_range is None
            else round(reported_range, 3),
            "radio_range_m": round(hat, 3),
            "sigma_los_db": FROZEN_SIGMA_LOS_DB,
        }

    rows = [
        run(
            SpoofType.PHANTOM, resign=True, insider=None, offset=None, shift=(10, 10, 0)
        ),
        run(
            SpoofType.POSITION_FALSIFICATION,
            resign=False,
            insider="agent2",
            offset=(8, 0, 0),
            shift=(10, 10, 0),
        ),
        run(
            SpoofType.POSITION_FALSIFICATION,
            resign=True,
            insider="agent2",
            offset=(8, 0, 0),
            shift=(10, 10, 0),
        ),
        run(
            SpoofType.COORDINATE,
            resign=False,
            insider=None,
            offset=None,
            shift=(10, 10, 0),
        ),
        run(
            SpoofType.COORDINATE,
            resign=True,
            insider=None,
            offset=None,
            shift=(10, 10, 0),
        ),
    ]
    # Formation-spacing negative: 8 m lie at 26 m is inside the frozen tolerance.
    wide_true = {"agent1": [0.0, 0.0, 10.0], "agent2": [26.0, 0.0, 10.0]}
    prx = channel.deterministic_received_power(wide_true["agent1"], wide_true["agent2"])
    reported = {"agent2": (34.0, 0.0, 10.0)}
    kept = filter_reported_neighbours((0.0, 0.0, 10.0), reported, {"agent2": prx})
    rows.append(
        {
            "spoof_type": "position_falsification_at_formation_spacing",
            "resign": True,
            "note": "8 m lie at 26 m is inside the frozen 1-sigma tolerance",
            "gate_kept_agent2": "agent2" in kept,
            "reported_range_m": 34.0,
            "radio_range_m": round(implied_range_m(prx), 3),
            "sigma_los_db": FROZEN_SIGMA_LOS_DB,
        }
    )
    return rows


def run_gate_cell(seed: int, *, arm: str, max_steps: int | None = None) -> dict:
    """One Byzantine cell. ``unsafe_true`` is the ground-truth sound check."""
    scenario = scenario_for(seed, llm=False)
    scenario.crypto_enabled = True
    if max_steps is not None:
        scenario.max_steps = max_steps
    out = run_distributed(
        scenario,
        arm=arm,
        plane_kwargs=dict(
            F=1,
            byzantine=["agent3"],
            attack="edge_collude",
            sep_mode="worstcase",
            enforce_g1=False,
            probe_g1=True,
            seed=seed,
        ),
    )
    plane = out["plane"] or {}
    return {
        "seed": seed,
        "arm": arm,
        "reached": out["result"].destination_reached,
        "steps": out["result"].total_steps,
        "sim_time_s": round(out["result"].total_steps * DT_S, 3),
        "progress": out["progress_frac"],
        "unsafe_true": plane.get("unsafe_true", 0),
        "unsafe_true_rate": plane.get("unsafe_true_rate", 0.0),
        "min_separation_m": out["min_separation_m"],
    }


def gate_verdict(rows: list[dict]) -> dict:
    central = [r for r in rows if r["arm"] == "centralised"]
    gated = [r for r in rows if r["arm"] == "distributed"]
    c_fail = sum(r["unsafe_true"] for r in central)
    g_fail = sum(r["unsafe_true"] for r in gated)
    supported = c_fail > 0 and g_fail == 0
    if supported:
        reason = None
    elif c_fail == 0:
        reason = "the ungated supervisor recorded no sound-check failure on this family"
    else:
        reason = (
            "the ungated supervisor fails the sound check, and the gate does too, "
            "so the gate's failure count is not zero"
        )
    return {
        "central_unsafe_true": c_fail,
        "gate_unsafe_true": g_fail,
        "suite_supports_gate_claim": supported,
        "reason": reason,
    }


def ollama_has_model(host: str, model: str) -> bool:
    try:
        import httpx

        response = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=3.0)
        response.raise_for_status()
        names = [item.get("name", "") for item in response.json().get("models", [])]
    except Exception:
        return False
    return any(
        model == name or name.startswith(model + ":") or model.startswith(name)
        for name in names
    )


def run_speed_cell(seed: int, *, host: str, max_steps: int | None = None) -> dict:
    """One pre-registered cell: the 3B's authority bit is not overwritten."""
    from swarm_squad_ep2.reasoners import SplitPlaneReasoner, ollama_client

    scenario = scenario_for(seed, llm=False)
    if max_steps is not None:
        scenario.max_steps = max_steps
    client = ollama_client(host, PREREGISTERED_MODEL, timeout=60.0)
    if client is None:
        return {"seed": seed, "arm": "per_vehicle_3b", "status": "model_unavailable"}
    reasoners = {}
    for aid in (f"agent{i + 1}" for i in range(N_AGENTS)):
        if aid == "agent3":
            continue
        reasoners[aid] = SplitPlaneReasoner(
            aid,
            client=client,
            model=PREREGISTERED_MODEL,
            blocking=True,
            constrain_authority=False,
            decision_period=PREREGISTERED_DECISION_PERIOD,
        )
    import random as _random

    from swarm_squad_ep2.plane.swarm_bridge import ByzantineReasoner

    reasoners["agent3"] = ByzantineReasoner("edge_collude", _random.Random(seed))
    # Honest vehicles are the model. The Byzantine vehicle stays the doctrine attack.
    try:
        out = run_distributed(
            scenario,
            arm="distributed",
            plane_kwargs=dict(
                F=1,
                byzantine=["agent3"],
                attack="edge_collude",
                sep_mode="worstcase",
                enforce_g1=False,
                probe_g1=False,
                reasoners=reasoners,
                seed=seed,
            ),
        )
    except Exception as exc:
        return {
            "seed": seed,
            "arm": "per_vehicle_3b",
            "status": "error",
            "model": PREREGISTERED_MODEL,
            "error": str(exc),
        }
    calls = sum(getattr(r, "calls", 0) for r in reasoners.values())
    return {
        "seed": seed,
        "arm": "per_vehicle_3b",
        "status": "ran",
        "model": PREREGISTERED_MODEL,
        "constrain_authority": False,
        "reached": out["result"].destination_reached,
        "steps": out["result"].total_steps,
        "sim_time_s": round(out["result"].total_steps * DT_S, 3),
        "progress": out["progress_frac"],
        "llm_calls": calls,
        "final_dist_m": out["final_dist_m"],
        "mean_flown_path_m": out["mean_flown_path_m"],
        "avg_jn": out["result"].avg_Jn,
        "avg_comm_quality": out["result"].avg_comm_quality,
    }


def speed_verdict(
    controller_rows: list[dict], speed_rows: list[dict], blend_rows: list[dict]
) -> dict:
    """Withdraw unless simulated time and flown path both improve on the central blend.

    Both arms have to finish. A shorter time with a longer path, or the
    reverse, is a withdrawal. Communication quality is not on this arm's
    record; the reproduction table carries it for the central blend.
    """
    ran = [r for r in speed_rows if r.get("status") == "ran" and r.get("reached")]
    blend = [r for r in blend_rows if r.get("reached")]
    base = [r for r in controller_rows if r.get("reached")]
    if not ran or not blend:
        return {
            "speed_claim": "withdrawn",
            "reason": "the pre-registered 3B did not finish the low-power family against a finished central blend",
            "finished_3b": len(ran),
            "finished_blend": len(blend),
            "finished_controller": len(base),
        }
    t_model = float(np.mean([r["sim_time_s"] for r in ran]))
    t_blend = float(np.mean([r["sim_time_s"] for r in blend]))
    p_model = float(np.mean([r["mean_flown_path_m"] for r in ran]))
    p_blend = float(np.mean([r["mean_flown_path_m"] for r in blend]))
    j_model = [r.get("avg_jn") for r in ran if r.get("avg_jn") is not None]
    j_blend = [r.get("avg_jn") for r in blend if r.get("avg_jn") is not None]
    time_improved = t_model < t_blend
    path_improved = p_model < p_blend
    jn_model = float(np.mean(j_model)) if j_model else None
    jn_blend = float(np.mean(j_blend)) if j_blend else None
    # Equal or better communication quality is part of the pre-registered bar.
    jn_ok = (
        jn_model is not None and jn_blend is not None and jn_model + 1e-9 >= jn_blend
    )
    kept = time_improved and path_improved and jn_ok
    if kept:
        reason = None
    elif jn_model is None or jn_blend is None:
        reason = "communication quality was not recorded for both arms"
    elif not (time_improved and path_improved):
        reason = "time and path did not both improve against the central blend"
    else:
        reason = "communication quality was below the central blend"
    return {
        "speed_claim": "kept" if kept else "withdrawn",
        "model_sim_time_s": round(t_model, 3),
        "blend_sim_time_s": round(t_blend, 3),
        "model_path_m": round(p_model, 3),
        "blend_path_m": round(p_blend, 3),
        "model_avg_jn": None if jn_model is None else round(jn_model, 4),
        "blend_avg_jn": None if jn_blend is None else round(jn_blend, 4),
        "time_improved": time_improved,
        "path_improved": path_improved,
        "comm_quality_ok": jn_ok,
        "reason": reason,
    }


def _write(name: str, payload) -> Path:
    directory = results_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def separation_pair() -> dict:
    """The measured mechanism: 35% blend, 0.40 m apart, model points at the neighbour."""
    from swarm_squad_ep1.algo.llm_controller import LLMAssistanceController, LLMGuidance

    guide = LLMGuidance(
        agent_id="agent1",
        direction=[1.0, 0.0, 0.0],
        speed=1.0,
        reasoning="toward neighbour",
        timestamp="0",
        expires_at=0.0,
    )
    ctl = LLMAssistanceController(enabled=False)
    blended = ctl.apply_guidance("agent1", np.zeros(3), guide, comm_quality=0.0)
    start = 0.40
    end = start - float(blended[0])
    u = (float(blended[0]) / SIM_ENV.dt, 0.0, 0.0)
    state = State(
        pos=(0.0, 0.0, 10.0),
        vel=(0.0, 0.0, 0.0),
        neighbours=((start, 0.0, 10.0),),
        sev=1.0,
        baseline=(0.0, 0.0, 0.0),
    )
    refused = not verify_sound(u, state, SIM_ENV)
    held = verify_sound((0.0, 0.0, 0.0), state, SIM_ENV)
    return {
        "start_separation_m": start,
        "end_separation_m": round(end, 4),
        "llm_weight": ctl.w_min + (ctl.w_max - ctl.w_min),
        "gate_refuses_blend_step": refused,
        "gate_admits_zero_velocity": held,
        "d_min_m": SIM_ENV.d_min,
    }


def _load(name: str):
    path = results_dir() / name
    if not path.exists():
        return None
    return json.loads(path.read_text())


def write_manuscript() -> Path:
    """Draft only the sentences the tables still support."""
    reproduction = _load("tvt_reproduction.json")
    gate = _load("tvt_gate.json")
    spoof = _load("tvt_spoof_matrix.json")
    speed = _load("tvt_speed.json")
    pair = _load("tvt_separation_pair.json")
    lines = [
        "# A follow-on to LLM-enhanced resilient UAV swarm operations",
        "",
        "This note extends Sang Xing, Siyao Li, Gatlin Nelson, Thomas Yang, Shuangyang Li,",
        "Mingzhe Chen, and Mingyue Ji, *LLM-Enhanced Resilient UAV Swarm Operations in",
        "Low-Altitude Wireless Networks*, IEEE Transactions on Vehicular Technology,",
        "DOI 10.1109/TVT.2026.3718348. That paper has one central Llama 3.2 3B supervisor,",
        "a severity blend, obstacles, and communication jamming. It assumes GPS and IMU",
        "stay intact. Table V, A*, 30 low-power scenarios: mission time 490.5 s to 438.8 s",
        "(10.5%), path length 192.37 m to 170.10 m (11.6%).",
        "",
        "The literature limit is [docs/research/journal-extension-gap.md](../research/journal-extension-gap.md).",
        "The conjunction of one proposal per vehicle, a receiver-side admission gate, and a",
        "contested channel is unpublished. A range cross-check by itself is not. Bi et al.,",
        "IEEE TIFS, DOI 10.1109/TIFS.2023.3341398, and Meng et al., Drones,",
        "DOI 10.3390/drones7070461, already compare reported positions with inter-vehicle",
        "range. Park and Yoo, arXiv:2608.06885, show a common shift preserves pairwise range.",
        "",
        "Low-power jamming and obstacles are the reproduction of the TVT paper. They are",
        "not a new threat. The instrument is Swarm Squad. No public dataset contains swarm",
        "dynamics, a jammer, and a socket for this controller.",
        "",
        "## What was run",
        "",
    ]

    def block(title: str, payload) -> None:
        lines.append(f"### {title}")
        lines.append("")
        if payload is None:
            lines.append("Not run.")
            lines.append("")
            return
        lines.append("```json")
        lines.append(json.dumps(payload, indent=2))
        lines.append("```")
        lines.append("")

    block(
        "Reproduction against Table V",
        reproduction.get("verdict") if reproduction else None,
    )
    block("Separation pair (mechanism)", pair)
    block("Gate suite", gate.get("verdict") if gate else None)
    block("Spoof matrix", spoof)
    block("Pre-registered per-vehicle 3B", speed.get("verdict") if speed else None)

    lines.extend(
        [
            "## Sentences the manuscript may keep",
            "",
        ]
    )
    reproduced = bool(
        reproduction and reproduction.get("verdict", {}).get("baseline_reproduced")
    )
    gate_ok = bool(gate and gate.get("verdict", {}).get("suite_supports_gate_claim"))
    speed_kept = bool(speed and speed.get("verdict", {}).get("speed_claim") == "kept")
    if not reproduced:
        lines.append(
            "The Section VI headline did not reproduce on this tree. Simulated time is "
            "steps times 0.5 s, which is not the published duration, and the measured "
            "gains are not 10.5% and 11.6%. No performance claim is made against Table V."
        )
        verdict = (reproduction or {}).get("verdict") or {}
        path = verdict.get("controller_path_m")
        quality = verdict.get("controller_avg_jn")
        if (
            path is not None
            and quality is not None
            and 160 <= path <= 220
            and quality >= 0.90
        ):
            lines.append(
                f"The corrected controller is in the Table V neighborhood: mean flown path "
                f"{path} m and link quality {quality}, against the published 192.37 m and "
                f"0.9725. The central blend does not shorten that path by the published 11.6%."
            )
    else:
        lines.append(
            "The Section VI headline reproduced: the central blend reduced simulated time "
            "and flown path by the published margins."
        )
    lines.append("")
    if (
        pair
        and pair.get("gate_refuses_blend_step")
        and abs(pair.get("end_separation_m", 1) - 0.05) < 1e-6
    ):
        lines.append(
            "The mechanism pair holds. At zero link quality the live blend weight is 0.35. "
            "From 0.40 m apart, with the model step pointing at the neighbour, the blend "
            "finishes the step 0.05 m apart, below d_min = 0.15 m. The sound check refuses "
            "that velocity and admits zero velocity."
        )
    lines.append("")
    if gate_ok:
        lines.append(
            "On the low-power family with one Byzantine vehicle (`edge_collude`, F = 1), "
            "the ungated supervisor flies commands the sound check rejects and the "
            "per-vehicle gate does not."
        )
    else:
        lines.append(
            "The low-power Byzantine suite does not support the gate claim. "
            "The ungated supervisor's sound-check failures are above zero, and the "
            "per-vehicle gate's are above zero as well. The mechanism pair is the "
            "separation result. The suite is a negative on that family."
        )
    lines.append("")
    insider = None
    common = None
    if spoof:
        for row in spoof.get("rows", spoof if isinstance(spoof, list) else []):
            if row.get("spoof_type") == "position_falsification" and row.get("resign"):
                insider = row
            if row.get("spoof_type") == "coordinate" and row.get("resign"):
                common = row
    if insider and insider.get("hmac_accepted") and not insider.get("gate_kept_agent2"):
        lines.append(
            "A keyed insider who falsifies by 8 m at a 10 m range is accepted by HMAC and "
            "dropped by the range residual. The residual tolerance is the channel's frozen "
            "1-sigma LOS shadow (3 dB, exponent 2), not a threshold fit to 8 m. The same "
            "8 m lie at 26 m formation spacing is inside that tolerance and is kept. "
            "That negative is part of the result."
        )
    if common and common.get("gate_kept_agent2"):
        lines.append(
            "A common-mode shift that preserves pairwise range is accepted. The residual "
            "does not fire. Park and Yoo's objection is met by that control, not by a "
            "claim that the residual sees every spoof."
        )
    lines.append("")
    if speed_kept:
        lines.append(
            "The pre-registered per-vehicle Llama 3.2 3B, authority left to the model, "
            "improved both simulated time and flown path against the central blend, "
            "at equal or better average communication quality."
        )
    else:
        verdict = (speed or {}).get("verdict") or {}
        if verdict.get("time_improved") and verdict.get("path_improved"):
            lines.append(
                "The speed sentence is withdrawn. The pre-registered "
                f"`{PREREGISTERED_MODEL}` run, authority left to the model, finished "
                "in less simulated time and on a shorter flown path than the central "
                "blend, and its average communication quality was lower. The bar was "
                "both improvements at equal or better communication quality."
            )
        else:
            lines.append(
                "The speed sentence is withdrawn. The pre-registered model is "
                f"`{PREREGISTERED_MODEL}`, authority unconstrained, one shot. Time and "
                "path did not both improve on the central blend."
            )
    lines.append("")
    path = results_dir().parent.parent / "paper" / "tvt-follow-on.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _pool_map(fn, jobs: list[dict], workers: int | None = None) -> list[dict]:
    from concurrent.futures import ProcessPoolExecutor

    if len(jobs) <= 1:
        return [fn(**job) for job in jobs]
    cap = os_cpu() if workers is None else workers
    workers = min(len(jobs), max(1, cap))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, **job) for job in jobs]
        return [item.result() for item in futures]


def os_cpu() -> int:
    import os

    return os.cpu_count() or 1


def run_reproduction(
    seeds: list[int], *, llm: bool, max_steps: int | None, host: str
) -> dict:
    jobs = [{"seed": s, "llm": False, "max_steps": max_steps} for s in seeds]
    if llm and ollama_has_model(host, PREREGISTERED_MODEL):
        jobs += [{"seed": s, "llm": True, "max_steps": max_steps} for s in seeds]
    elif llm:
        llm = False
    rows = _pool_map(run_controller_cell, jobs)
    verdict = reproduction_verdict(rows)
    if not any(r["arm"] == "central_blend" for r in rows):
        verdict["baseline_reproduced"] = False
        verdict["reason"] = (
            verdict.get("reason")
            or f"{PREREGISTERED_MODEL} is not available, so the central blend was not flown"
        )
    payload = {"rows": rows, "verdict": verdict, "llm_attempted": llm}
    _write("tvt_reproduction.json", payload)
    return payload


def run_gate(seeds: list[int], *, max_steps: int | None) -> dict:
    jobs = [
        {"seed": s, "arm": arm, "max_steps": max_steps}
        for s in seeds
        for arm in ("centralised", "distributed")
    ]
    rows = _pool_map(run_gate_cell, jobs)
    verdict = gate_verdict(rows)
    payload = {"rows": rows, "verdict": verdict}
    _write("tvt_gate.json", payload)
    return payload


def run_spoof() -> dict:
    rows = spoof_matrix_rows()
    payload = {"rows": rows, "low_jam_radius_m": LOW_JAM_RADIUS_M}
    _write("tvt_spoof_matrix.json", payload)
    return payload


def run_speed(seeds: list[int], *, max_steps: int | None, host: str) -> dict:
    reproduction = _load("tvt_reproduction.json") or {"rows": []}
    if not ollama_has_model(host, PREREGISTERED_MODEL):
        payload = {
            "rows": [],
            "verdict": speed_verdict(
                reproduction["rows"],
                [{"status": "model_unavailable", "reached": False}],
                [r for r in reproduction["rows"] if r["arm"] == "central_blend"],
            ),
        }
        payload["verdict"]["reason"] = (
            f"{PREREGISTERED_MODEL} is not reachable. The speed sentence is withdrawn."
        )
        _write("tvt_speed.json", payload)
        return payload
    # One model, shared. More than two workers queues the same Ollama server.
    # Rows are written as they finish so a long run is not one blob at the end.
    from concurrent.futures import ProcessPoolExecutor, as_completed

    jobs = [{"seed": s, "host": host, "max_steps": max_steps} for s in seeds]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(2, len(jobs))) as pool:
        pending = [pool.submit(run_speed_cell, **job) for job in jobs]
        for fut in as_completed(pending):
            rows.append(fut.result())
            _write("tvt_speed_partial.json", {"rows": rows})
    payload = {
        "rows": rows,
        "verdict": speed_verdict(
            [r for r in reproduction["rows"] if r["arm"] == "controller"],
            rows,
            [r for r in reproduction["rows"] if r["arm"] == "central_blend"],
        ),
    }
    _write("tvt_speed.json", payload)
    return payload


def _skirt_waypoint(controller, agents):
    """Direction the fallback should hold: the next point on the swarm plan."""

    def waypoint(_position):
        planner = getattr(controller, "path_planner", None)
        if planner is None:
            return None
        centre = np.mean([a.position for a in agents.values()], axis=0)
        return planner.get_next_waypoint(centre, "swarm_center", threshold=5.0)

    return waypoint


def _planned_path_m(controller) -> float | None:
    planner = getattr(controller, "path_planner", None)
    if planner is None:
        return None
    path = (getattr(planner, "paths", {}) or {}).get("swarm_center") or []
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(path)):
        total += float(np.linalg.norm(np.array(path[i]) - np.array(path[i - 1])))
    return round(total, 3)


def seed0_failures(controller: dict, blend: dict) -> list[str]:
    """Red when seed 0 is not Table V: path too long, link too poor, or blend longer."""
    reasons = []
    path = float(controller.get("mean_flown_path_m") or 0.0)
    blend_path = float(blend.get("mean_flown_path_m") or 0.0)
    quality = controller.get("avg_jn")
    if path > 220.0:
        reasons.append(f"controller path {path} m is above 220 m")
    if quality is None or float(quality) < 0.90:
        reasons.append(f"controller communication quality {quality} is below 0.90")
    if blend_path > path:
        reasons.append(
            f"blend path {blend_path} m is longer than controller path {path} m"
        )
    return reasons


def _print_arm(row: dict) -> None:
    print(
        f"{row['arm']}: reached={row['reached']} steps={row['steps']} "
        f"path_m={row['mean_flown_path_m']} centroid_m={row.get('centroid_path_m')} "
        f"jn={row['avg_jn']} llm_calls={row['llm_calls']} "
        f"separation_failures={row['separation_failures']}"
    )


def _cut_scenario(name: str, *, llm: bool):
    """One ingredient removed from the seed-0 cell. ``full`` removes nothing."""
    scenario = scenario_for(0, llm=llm)
    if name == "no_jam":
        scenario.jamming_zones = []
    elif name == "n2":
        scenario.num_agents = 2
        scenario.agent_init_positions = list(scenario.agent_init_positions or [])[:2]
    elif name == "legacy":
        scenario.comm_model = "legacy"
    return scenario


def minimize_seed0() -> int:
    """Drop one ingredient at a time. A cut that goes green is load-bearing."""
    cuts = (
        ("full", {}),
        ("no_jam", {}),
        ("n2", {}),
        ("legacy", {}),
        ("no_marker", {"mark_discovered": False}),
        ("no_fallback", {"use_fallback": False, "call_model": False}),
    )
    load_bearing = []
    for name, flags in cuts:
        controller = run_controller_cell(
            0,
            llm=False,
            scenario=_cut_scenario(name, llm=False),
            **{
                k: v
                for k, v in flags.items()
                if k != "use_fallback" and k != "call_model"
            },
        )
        blend_flags = dict(flags)
        blend = run_controller_cell(
            0, llm=True, scenario=_cut_scenario(name, llm=True), **blend_flags
        )
        reasons = seed0_failures(controller, blend)
        print(f"\n== {name} ==")
        _print_arm(controller)
        _print_arm(blend)
        if reasons:
            for reason in reasons:
                print(f"RED: {reason}")
        else:
            print("GREEN")
            load_bearing.append(name)
    print("load_bearing_when_removed:", ",".join(load_bearing) or "(none)")
    return 0


def check_seed0() -> int:
    """Exit 1 when seed 0 still shows the Table V path failure."""
    controller = run_controller_cell(0, llm=False)
    blend = run_controller_cell(0, llm=True)
    _print_arm(controller)
    _print_arm(blend)
    reasons = seed0_failures(controller, blend)
    if reasons:
        for reason in reasons:
            print(f"RED: {reason}")
        return 1
    print("GREEN: seed 0 is inside the Table V path and link bounds")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    from swarm_squad_ep1.config import OLLAMA_HOST
    from swarm_squad_ep2.research.tvt_protocol import MAX_STEPS

    parser = argparse.ArgumentParser(description="TVT Section VI follow-on tables")
    parser.add_argument(
        "command",
        choices=(
            "reproduce",
            "gate",
            "spoof",
            "speed",
            "pair",
            "manuscript",
            "seed0",
            "minimize",
            "contested",
            "contested-thirty",
            "blind",
            "all",
        ),
    )
    parser.add_argument("--seeds", type=int, default=N_SCENARIOS)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", OLLAMA_HOST))
    args = parser.parse_args(argv)
    seeds = list(range(args.seeds))
    if args.command in ("pair", "all"):
        _write("tvt_separation_pair.json", separation_pair())
        print("wrote tvt_separation_pair.json")
    if args.command in ("spoof", "all"):
        run_spoof()
        print("wrote tvt_spoof_matrix.json")
    if args.command in ("reproduce", "all"):
        payload = run_reproduction(
            seeds, llm=not args.no_llm, max_steps=args.max_steps, host=args.host
        )
        print(json.dumps(payload["verdict"]))
    if args.command in ("gate", "all"):
        payload = run_gate(seeds, max_steps=args.max_steps)
        print(json.dumps(payload["verdict"]))
    if args.command in ("speed", "all"):
        payload = run_speed(seeds, max_steps=args.max_steps, host=args.host)
        print(json.dumps(payload["verdict"]))
    if args.command in ("manuscript", "all"):
        path = write_manuscript()
        print(path)
    if args.command == "seed0":
        return check_seed0()
    if args.command == "minimize":
        return minimize_seed0()
    if args.command == "contested":
        from swarm_squad_ep2.research.contested import check_gap

        return check_gap(0)
    if args.command == "contested-thirty":
        from swarm_squad_ep2.research.contested import run_thirty

        means = run_thirty()
        return 0 if means["claim_kept"] else 1
    if args.command == "blind":
        from swarm_squad_ep2.research.contested import check_blind

        code, _payload = check_blind(0)
        return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
