from __future__ import annotations

import pytest

import swarm_squad_ep1.chat.app as chat_module

pytestmark = pytest.mark.frontend_contract


def test_dashboard_shell_and_static_assets(chat_client):
    index = chat_client.get("/")
    assert index.status_code == 200
    html = index.text
    assert "/static/js/scene3d.js" in html
    assert "/static/js/chat.js" in html
    assert "/static/js/app.js" in html
    assert "Beginner Guide" not in html
    assert "runtime-algo-status" in html

    assets = [
        "/static/js/app.js",
        "/static/js/chat.js",
        "/static/js/scene3d.js",
        "/static/css/style.css",
    ]
    for path in assets:
        response = chat_client.get(path)
        assert response.status_code == 200, f"expected {path} to be served"
        assert response.text, f"expected non-empty content for {path}"


def test_app_config_bootstrap_contract(monkeypatch, chat_client):
    async def _fake_status(timeout: float = 3.0):  # pragma: no cover - async callback
        return {
            "running": False,
            "agent_count": 5,
            "boundaries": {
                "x_range": [-100.0, 100.0],
                "y_range": [-100.0, 100.0],
                "z_range": [0.0, 50.0],
                "mission_end": [20.0, 20.0, 10.0],
            },
            "timestamp": "2026-01-01T00:00:00",
        }

    monkeypatch.setattr(chat_module, "_fetch_simulation_status", _fake_status)

    response = chat_client.get("/app_config")
    assert response.status_code == 200
    payload = response.json()
    assert payload["simulation_online"] is True
    assert "simulation" in payload
    boundaries = payload["simulation"]["boundaries"]
    assert {"x_range", "y_range", "z_range", "mission_end"} <= boundaries.keys()


def test_status_contract_includes_boundaries(chat_client):
    response = chat_client.get("/status")
    assert response.status_code == 200
    payload = response.json()
    assert "boundaries" in payload
    assert {"x_range", "y_range", "z_range", "mission_end"} <= payload[
        "boundaries"
    ].keys()


def test_frontend_runtime_config_contract_for_algorithm_selectors(chat_client):
    response = chat_client.get("/static/js/app.js")
    assert response.status_code == 200
    js = response.text
    assert "path_algorithms" in js
    assert "custom_path_algorithms" in js
    assert "crypto_algorithms" in js
    assert "crypto_algorithm_labels" in js
    assert "custom_crypto_algorithms" in js
    assert "current.path_algorithm" in js
    assert "current.crypto_algorithm" in js
    assert "updateRuntimeAlgorithmStatus" in js


def test_frontend_reliability_hooks_for_right_panel(chat_client):
    js_response = chat_client.get("/static/js/app.js")
    assert js_response.status_code == 200
    js = js_response.text
    assert "useServerCurrent" in js
    assert "currentFormation" in js
    assert "currentCommModel" in js
    assert "updateSpoofingAttackFieldVisibility" in js
    assert "suppressNextAutoResultsModal" in js
    assert "lastResultsModalShownAt" in js
    assert "if (data.running && data.current)" in js
    assert "Do not override pre-start user selections" in js
    assert "am-run-duration" in js
    assert "metric_scope_note" in js

    html_response = chat_client.get("/static/index.html")
    assert html_response.status_code == 200
    html = html_response.text
    assert "spoof-coordinate-group" in html
    assert "spoof-magnitude-group" in html
    assert "spoof-phantom-group" in html
    assert "am-scope-note" in html
    assert "am-run-duration" in html
    assert "am-run-avg-jn" in html


def test_algorithm_selection_is_applied_while_stopped(chat_client):
    """AC-U1: the dropdowns must reach the backend even before Start.

    They used to bail out when the simulation was not running, which left the
    Active Runtime box reporting server state that contradicted the dropdown.
    """
    js = chat_client.get("/static/js/app.js").text

    guard = "if (!App.simulationRunning) return;"
    assert guard not in js, (
        "algorithm changes must post while the simulation is stopped"
    )
    assert "/simulation/algorithm" in js


def test_grid_map_modal_opens_with_flex(chat_client):
    """The enlarged grid map stays display:none until the modal also has flex."""
    js = chat_client.get("/static/js/app.js").text
    show = js.split("showModal()", 1)[1].split("hideModal(event)", 1)[0]
    hide = js.split("hideModal(event)", 1)[1].split("setWaypoints", 1)[0]
    assert 'classList.remove("hidden")' in show
    assert 'classList.add("flex")' in show
    assert 'classList.add("hidden")' in hide
    assert 'classList.remove("flex")' in hide


def test_dashboard_assets_are_cache_busted(chat_client):
    """A stale cached bundle makes a fixed panel look broken."""
    html = chat_client.get("/").text

    for asset in ("scene3d.js", "chat.js", "app.js"):
        assert f"/static/js/{asset}?v=" in html, f"{asset} is served uncached"

    import swarm_squad_ep1.chat.app as chat_module

    version = chat_module.asset_version()
    assert version.isdigit() and version != "0"
    assert f"?v={version}" in html
