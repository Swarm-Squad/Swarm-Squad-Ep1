"""Ep2 additions to the Ep1 simulation API (port 5001).

Registered onto Ep1's existing FastAPI app rather than a fork, so the simulation state,
the vehicle plane and every Ep1 endpoint stay exactly as they are and there is only one
source of truth for agents, zones and metrics.
"""

from __future__ import annotations

import os

os.environ["SWARM_SQUAD_SKIRT"] = "1"

import asyncio
from typing import Any

from fastapi import BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect

import swarm_squad_ep1.simulation.api as sim
from swarm_squad_ep1.algo.llm_controller import get_llm_controller
from swarm_squad_ep1.config import LLM_MODEL, MISSION_END, OLLAMA_HOST
from swarm_squad_ep2.reasoning import MODES, get_reasoning_manager
from swarm_squad_ep2.rooms import get_room_source

app = sim.app


def apply_contested_scene() -> None:
    """Show the contested cell when this process was started as the Ep2 scene."""
    from swarm_squad_ep2.research.contested import install_scene

    install_scene(sim)


ROOM_PUSH_INTERVAL = 0.25  # seconds between socket frames while events are flowing


def _vehicle_ids() -> list[str]:
    """Real vehicles only. A phantom is a spoofed radio source, not something we fly."""
    return [
        agent_id
        for agent_id, state in sim.agent_states.items()
        if not getattr(state, "is_phantom", False)
    ]


def _skirt_waypoint(_position):
    """Next point on the swarm plan, so a central blend holds the skirt."""
    controller = sim.get_controller()
    planner = getattr(controller, "path_planner", None)
    if planner is None or not sim.agent_states:
        return None
    import numpy as np

    centre = np.mean([state.position for state in sim.agent_states.values()], axis=0)
    return planner.get_next_waypoint(centre, "swarm_center", threshold=5.0)


def _install_plane():
    """Build and install the assistance controller for the next run.

    Must happen before ``/simulation/start``: the simulation loop binds its assistance
    controller once, at loop entry.
    """
    manager = get_reasoning_manager()
    llm = get_llm_controller()
    llm.waypoint_fn = _skirt_waypoint
    return manager.install(
        agent_ids=_vehicle_ids(),
        controller=sim.get_controller(),
        bus=sim.get_mavlink_bus() if sim.mavlink_enabled else None,
        crypto=sim.get_crypto_auth() if sim.mavlink_enabled else None,
        destination=tuple(MISSION_END),
        llm_host=OLLAMA_HOST,
        llm_model=LLM_MODEL,
    )


@app.get("/simulation/reasoning_mode")
async def get_reasoning_mode():
    return get_reasoning_manager().status()


@app.post("/simulation/reasoning_mode")
async def set_reasoning_mode(payload: dict[str, Any]):
    """Select central (one blended supervisor) or distributed (one gated agent per vehicle)."""
    manager = get_reasoning_manager()
    mode = payload.get("mode")
    if mode is not None:
        try:
            manager.set_mode(str(mode))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if "use_live_llm" in payload:
        manager.use_live_llm = bool(payload["use_live_llm"])
    if "F" in payload:
        manager.F = max(0, int(payload["F"]))
    if "sep_mode" in payload:
        sep = str(payload["sep_mode"])
        if sep not in ("static", "worstcase", "reported"):
            raise HTTPException(status_code=400, detail=f"unknown sep_mode {sep!r}")
        manager.sep_mode = sep
    if "enforce_g1" in payload:
        manager.enforce_g1 = bool(payload["enforce_g1"])

    # Install immediately so a plain Ep1 /simulation/start also picks up the new mode.
    _install_plane()
    return {"success": True, **manager.status()}


@app.get("/simulation/plane/byzantine")
async def get_byzantine():
    return get_reasoning_manager().status()["byzantine"]


@app.post("/simulation/plane/byzantine")
async def set_byzantine(payload: dict[str, Any]):
    """Research control: compromise one vehicle's reasoning agent. Off by default."""
    manager = get_reasoning_manager()
    try:
        manager.set_byzantine(payload.get("agent_id"), payload.get("failure_class"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    agent_id = manager.byzantine_agent
    if agent_id and agent_id not in _vehicle_ids():
        raise HTTPException(status_code=404, detail=f"unknown vehicle {agent_id!r}")

    _install_plane()
    return {"success": True, **manager.status()["byzantine"]}


@app.post("/simulation/plane/start")
async def start_with_plane(config: dict[str, Any], background_tasks: BackgroundTasks):
    """Install the selected reasoning controller, then start the inherited loop."""
    _install_plane()
    result = await sim.start_simulation(config, background_tasks)
    manager = get_reasoning_manager()
    if isinstance(result, dict):
        result = {
            **result,
            "reasoning_mode": manager.mode,
            "plane_active": manager.plane is not None,
        }
    return result


@app.get("/simulation/plane/status")
async def plane_status():
    return get_reasoning_manager().status()


@app.get("/simulation/plane/audit")
async def plane_audit(limit: int = 100):
    """Interface I5: one entry per gate decision per vehicle."""
    manager = get_reasoning_manager()
    return {
        "mode": manager.mode,
        "entries": manager.audit(limit=max(1, min(limit, 400))),
    }


@app.get("/simulation/plane/records")
async def plane_records(limit: int = 60):
    """Interface I2/I3: delivered proposal records, with their R3 renders."""
    manager = get_reasoning_manager()
    return {
        "mode": manager.mode,
        "records": manager.records(limit=max(1, min(limit, 200))),
    }


@app.get("/simulation/plane/digests")
async def plane_digests():
    """Interface I1: what each vehicle's reasoner was shown this round."""
    manager = get_reasoning_manager()
    return {"mode": manager.mode, "digests": manager.digests()}


# ---- room events: one synthesizer, two transports -----------------------------


def _collect_room_events() -> int:
    manager = get_reasoning_manager()
    supervisor: list[dict] = []
    if manager.mode == "central":
        controller = get_llm_controller()
        getter = getattr(controller, "get_active_guidance_for_visualization", None)
        if callable(getter):
            try:
                supervisor = list(getter())
            except (
                Exception
            ):  # pragma: no cover - visualization must never break the stream
                supervisor = []
    return get_room_source().collect(
        agents=sim.agent_states,
        plane=manager.plane,
        supervisor_guidance=supervisor,
        mode=manager.mode,
        controller=sim.get_controller(),
    )


@app.get("/rooms/events")
async def room_events(since: int = 0, limit: int = 300):
    """Pull transport. Same events the socket pushes, from ``seq > since``."""
    _collect_room_events()
    source = get_room_source()
    return {
        "seq": source.seq,
        "events": source.events_since(since, limit=max(1, min(limit, 500))),
        "status": get_reasoning_manager().status(),
    }


@app.websocket("/ws/rooms")
async def room_socket(websocket: WebSocket):
    """Push transport. Frames are ``{"seq", "events", "status"}``; a frame with no events is a heartbeat."""
    await websocket.accept()
    source = get_room_source()
    cursor = source.seq  # only what happens from now on
    idle_frames = 0
    try:
        while True:
            _collect_room_events()
            events = source.events_since(cursor, limit=300)
            if events:
                cursor = events[-1]["seq"]
                idle_frames = 0
                await websocket.send_json(
                    {
                        "seq": cursor,
                        "events": events,
                        "status": get_reasoning_manager().status(),
                    }
                )
            else:
                idle_frames += 1
                if (
                    idle_frames % 8 == 0
                ):  # ~2 s heartbeat keeps the client's indicator honest
                    await websocket.send_json(
                        {
                            "seq": cursor,
                            "events": [],
                            "status": get_reasoning_manager().status(),
                        }
                    )
            await asyncio.sleep(ROOM_PUSH_INTERVAL)
    except WebSocketDisconnect:
        return
    except Exception:  # pragma: no cover - a closing socket raises a variety of things
        return


__all__ = ["app", "MODES"]
