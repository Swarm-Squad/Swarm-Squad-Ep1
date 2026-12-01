"""Ep2 dashboard shell (port 5000).

A thin FastAPI app in front of Ep1's chat app: Ep2 owns ``/`` and its own assets, adds
proxies for the reasoning-plane endpoints, and mounts Ep1's app as the fallback so every
existing endpoint (``/chat``, ``/agents``, ``/simulation/*``, ``/static/*``, ``/tools``)
keeps working untouched. Route order does the work -- Starlette matches in registration
order, so the mount at the end is a catch-all.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.routing import Mount
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import swarm_squad_ep1.chat.app as ep1_chat

PACKAGE_DIR = Path(__file__).resolve().parent
STATIC_DIR = PACKAGE_DIR / "gui" / "static"
if not STATIC_DIR.exists():  # pragma: no cover - packaging guard
    raise RuntimeError(f"Missing packaged Ep2 GUI assets at: {STATIC_DIR}")

templates = Jinja2Templates(directory=str(STATIC_DIR))


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Run Ep1's chat startup ourselves.

    A mounted sub-application's lifespan is not triggered by its parent, so without this
    Ep1's static mount and its LLM-target loop would never start.
    """
    await ep1_chat._run_chat_startup(ep1_chat.app)
    try:
        yield
    finally:
        await ep1_chat._run_chat_shutdown()


app = FastAPI(
    title="Swarm Squad Ep2",
    description="Distributed reasoning plane dashboard",
    lifespan=lifespan,
)

# Ep2's page loads Ep1's bundles, so the fingerprint has to cover both trees or an Ep1-only
# edit would be served from cache.
EP1_STATIC_DIR = ep1_chat.STATIC_DIR


def asset_version() -> str:
    """Same cache-busting fingerprint Ep1 uses, for the same reason."""
    latest = 0.0
    for directory in (STATIC_DIR, EP1_STATIC_DIR):
        for pattern in ("js/*.js", "css/*.css"):
            for path in directory.glob(pattern):
                try:
                    latest = max(latest, path.stat().st_mtime)
                except OSError:
                    continue
    return str(int(latest))


app.mount("/ep2/static", StaticFiles(directory=str(STATIC_DIR)), name="ep2-static")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request, "index.html", {"asset_version": asset_version()}
    )


# ---- reasoning-plane proxies (must precede the Ep1 mount) -------------------


@app.get("/simulation/reasoning_mode")
async def get_reasoning_mode():
    return await ep1_chat._proxy_sim_json(
        "GET",
        "/simulation/reasoning_mode",
        timeout=5.0,
        on_exception_payload={"mode": "central", "plane_active": False},
    )


@app.post("/simulation/reasoning_mode")
async def set_reasoning_mode(request: Request):
    payload: dict[str, Any] = await request.json()
    return await ep1_chat._proxy_sim_json(
        "POST", "/simulation/reasoning_mode", json_body=payload, timeout=20.0
    )


@app.post("/simulation/plane/byzantine")
async def set_byzantine(request: Request):
    payload: dict[str, Any] = await request.json()
    return await ep1_chat._proxy_sim_json(
        "POST", "/simulation/plane/byzantine", json_body=payload, timeout=20.0
    )


@app.post("/simulation/plane/start")
async def start_with_plane(request: Request):
    payload: dict[str, Any] = await request.json()
    return await ep1_chat._proxy_sim_json(
        "POST", "/simulation/plane/start", json_body=payload, timeout=30.0
    )


@app.get("/simulation/speed")
async def get_speed():
    return await ep1_chat._proxy_sim_json(
        "GET", "/simulation/speed", timeout=5.0, on_exception_payload={"speed": 1.0}
    )


@app.post("/simulation/speed")
async def set_speed(request: Request):
    payload: dict[str, Any] = await request.json()
    return await ep1_chat._proxy_sim_json(
        "POST", "/simulation/speed", json_body=payload, timeout=5.0
    )


@app.get("/simulation/plane/status")
async def plane_status():
    return await ep1_chat._proxy_sim_json(
        "GET",
        "/simulation/plane/status",
        timeout=5.0,
        on_exception_payload={"mode": "central", "plane_active": False},
    )


@app.get("/simulation/plane/audit")
async def plane_audit(limit: int = 100):
    return await ep1_chat._proxy_sim_json(
        "GET",
        "/simulation/plane/audit",
        params={"limit": limit},
        timeout=5.0,
        on_exception_payload={"entries": []},
    )


@app.get("/simulation/plane/records")
async def plane_records(limit: int = 60):
    return await ep1_chat._proxy_sim_json(
        "GET",
        "/simulation/plane/records",
        params={"limit": limit},
        timeout=5.0,
        on_exception_payload={"records": []},
    )


@app.get("/simulation/plane/digests")
async def plane_digests():
    return await ep1_chat._proxy_sim_json(
        "GET",
        "/simulation/plane/digests",
        timeout=5.0,
        on_exception_payload={"digests": {}},
    )


# ---- room events: pull proxy and socket relay --------------------------------


@app.get("/rooms/events")
async def room_events(since: int = 0, limit: int = 300):
    return await ep1_chat._proxy_sim_json(
        "GET",
        "/rooms/events",
        params={"since": since, "limit": limit},
        timeout=5.0,
        on_exception_payload={"seq": since, "events": [], "status": {}},
    )


@app.websocket("/ws/rooms")
async def room_socket(websocket: WebSocket):
    """Relay the simulation service's event socket to the browser.

    If the upstream is unreachable the browser socket closes, and the page falls back to
    pulling ``/rooms/events``; the rooms keep filling either way.
    """
    await websocket.accept()
    upstream_url = ep1_chat.SIMULATION_API_URL.replace("http", "ws", 1) + "/ws/rooms"
    try:
        import websockets
    except ImportError:  # pragma: no cover - uvicorn[standard] ships it
        await websocket.close(code=1011)
        return

    try:
        async with websockets.connect(
            upstream_url, open_timeout=5, max_size=4 * 1024 * 1024
        ) as upstream:
            async for frame in upstream:
                await websocket.send_text(
                    frame if isinstance(frame, str) else frame.decode()
                )
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.close(code=1011)
        except Exception:  # pragma: no cover - already gone
            pass


# ---- everything else is Ep1's, unchanged -----------------------------------
# Registered last so it only catches what Ep2 did not claim above.
app.router.routes.append(Mount("/", app=ep1_chat.app))
