"""Ep2 CLI: detached services survive the launching shell and can be managed later.

The detached path runs real child processes (``sleep``) so the pidfile, ``status`` and
``stop`` are exercised end to end; the uvicorn commands themselves are swapped out.
"""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

import swarm_squad_ep2.cli as cli
from swarm_squad_ep2 import runtime


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(runtime.STATE_DIR_ENV, str(tmp_path / "state"))
    return tmp_path / "state"


def _sleep_services(mode):
    return [
        runtime.Service(
            name="Simulation API (Ep2)",
            command=[sys.executable, "-c", "import time; time.sleep(60)"],
            port=59_871,
        ),
        runtime.Service(
            name="Dashboard (Ep2)",
            command=[sys.executable, "-c", "import time; time.sleep(60)"],
            port=59_872,
        ),
    ]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_cli_passes_detach_flag_through(monkeypatch):
    called = {}

    def _fake_launch(mode="dual", monitor=True, detach=False):
        called.update(mode=mode, monitor=monitor, detach=detach)
        return 0

    monkeypatch.setattr(cli.runtime, "launch", _fake_launch)
    assert cli.main(["services", "--detach", "--simulation-only"]) == 0
    assert called == {"mode": "simulation", "monitor": True, "detach": True}

    assert cli.main(["gui", "--detach"]) == 0
    assert called["detach"] is True and called["mode"] == "dual"

    # Default foreground path is unchanged.
    assert cli.main([]) == 0
    assert called["detach"] is False and called["monitor"] is True


def test_detach_writes_pidfile_and_stop_removes_it(state_dir, monkeypatch, capsys):
    monkeypatch.setattr(runtime, "_build_services", _sleep_services)
    monkeypatch.setattr(runtime, "check_qdrant", lambda: False)

    assert runtime.launch(mode="dual", detach=True) == 0
    record = json.loads((state_dir / "ep2.pid").read_text())
    assert record["mode"] == "dual"
    pids = [s["pid"] for s in record["services"]]
    assert len(pids) == 2 and all(_alive(p) for p in pids)
    assert {s["log"].rsplit("/", 1)[-1] for s in record["services"]} == {
        "simulation-api.log",
        "dashboard.log",
    }

    # Launching again while running is refused rather than doubling the processes.
    assert runtime.launch(mode="dual", detach=True) == 1
    assert "already running" in capsys.readouterr().out

    # status: alive but the fake ports are not bound -> "starting", exit code 1.
    assert cli.main(["status"]) == 1
    out = capsys.readouterr().out
    assert "Simulation API (Ep2)" in out and "starting" in out

    assert cli.main(["stop"]) == 0
    deadline = time.time() + 5
    while time.time() < deadline and any(_alive(p) for p in pids):
        time.sleep(0.05)
    assert not any(_alive(p) for p in pids)
    assert not (state_dir / "ep2.pid").exists()


def test_stop_and_status_without_pidfile_are_safe(state_dir, capsys):
    assert cli.main(["stop"]) == 0
    assert "nothing to stop" in capsys.readouterr().out
    assert cli.main(["status"]) == 1
    assert "no detached services recorded" in capsys.readouterr().out


def test_stop_on_stale_pidfile_cleans_up(state_dir, capsys):
    state_dir.mkdir(parents=True)
    # A pid that cannot be alive: pid_max on Linux is below 2**22 by default.
    (state_dir / "ep2.pid").write_text(
        json.dumps(
            {
                "mode": "dual",
                "services": [{"name": "Dashboard (Ep2)", "pid": 4_194_000, "port": 1}],
            }
        )
    )
    assert cli.main(["stop"]) == 0
    assert "stale" in capsys.readouterr().out
    assert not (state_dir / "ep2.pid").exists()
