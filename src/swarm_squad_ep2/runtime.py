"""Runtime launcher for Swarm Squad Ep2 services.

Reuses Ep1's ``ServiceManager`` and ports; only the two ASGI targets differ, and each of
those is Ep1's app with Ep2 routes added rather than a fork.

Two ways to run:

- foreground (default): ``launch()`` starts the services and monitors them until Ctrl+C.
- detached: ``launch(detach=True)`` starts each service in its own session with output
  going to ``.swarm-squad/<name>.log``, records the pids in ``.swarm-squad/ep2.pid`` and
  returns. ``status()`` and ``stop()`` read that file, so the services outlive the shell
  that launched them and can still be managed from a fresh one.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from swarm_squad_ep1.config import CHAT_API_PORT, SIM_API_PORT
from swarm_squad_ep1.runtime import Service, ServiceManager, check_qdrant

ServiceMode = Literal["dual", "simulation", "gui"]

STATE_DIR_ENV = "SWARM_SQUAD_STATE_DIR"


def state_dir() -> Path:
    """Where the pidfile and logs live. Overridable for tests and multi-checkout setups."""
    return Path(os.environ.get(STATE_DIR_ENV, ".swarm-squad"))


def pidfile() -> Path:
    return state_dir() / "ep2.pid"


def _build_services(mode: ServiceMode) -> list[Service]:
    services: list[Service] = []
    if mode in {"dual", "simulation"}:
        services.append(
            Service(
                name="Simulation API (Ep2)",
                command=[
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "swarm_squad_ep2.sim_api:app",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(SIM_API_PORT),
                ],
                port=SIM_API_PORT,
            )
        )
    if mode in {"dual", "gui"}:
        services.append(
            Service(
                name="Dashboard (Ep2)",
                command=[
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "swarm_squad_ep2.gui_api:app",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(CHAT_API_PORT),
                ],
                port=CHAT_API_PORT,
            )
        )
    return services


def _print_access_points(mode: ServiceMode) -> None:
    print("\n" + "=" * 60)
    print("ACCESS POINTS")
    print("=" * 60)
    if mode in {"dual", "gui"}:
        print(f"  Dashboard:       http://localhost:{CHAT_API_PORT}")
    if mode in {"dual", "simulation"}:
        print(f"  Simulation API:  http://localhost:{SIM_API_PORT}")
        print(
            f"  Reasoning mode:  http://localhost:{SIM_API_PORT}/simulation/reasoning_mode"
        )
    print("=" * 60 + "\n")


# ---- detached lifecycle -------------------------------------------------------


def _log_name(service: Service) -> str:
    return service.name.split(" (")[0].lower().replace(" ", "-") + ".log"


def _pid_alive(pid: int) -> bool:
    """True for a running process; a zombie (exited, unreaped) counts as gone."""
    try:
        os.waitpid(pid, os.WNOHANG)  # reap if it happens to be our own child
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as fh:
            state = fh.read().rsplit(")", 1)[-1].split()[0]
        return state != "Z"
    except OSError:
        return True


def _port_bound(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


def read_pidfile() -> dict | None:
    path = pidfile()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def launch_detached(mode: ServiceMode = "dual") -> int:
    """Start the services in their own sessions and record them in the pidfile."""
    existing = read_pidfile()
    if existing and any(
        _pid_alive(int(s["pid"])) for s in existing.get("services", [])
    ):
        print(f"[WARN] services already running (see {pidfile()}); run `stop` first")
        return 1

    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    started: list[dict] = []
    ok = True
    for service in _build_services(mode):
        log_path = directory / _log_name(service)
        log = open(log_path, "ab")  # noqa: SIM115 - handed to the child, closed by it
        try:
            child_env = os.environ.copy()
            if "sim_api:app" in " ".join(service.command):
                child_env["SWARM_SQUAD_CONTESTED"] = "1"
            proc = subprocess.Popen(
                service.command,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=child_env,
            )
        finally:
            log.close()
        time.sleep(1)
        if proc.poll() is not None:
            print(f"[ERROR] {service.name} exited immediately; see {log_path}")
            ok = False
            continue
        print(f"[OK] {service.name} detached (PID {proc.pid}) -> {log_path}")
        started.append(
            {
                "name": service.name,
                "pid": proc.pid,
                "port": service.port,
                "log": str(log_path),
            }
        )

    pidfile().write_text(
        json.dumps(
            {"mode": mode, "started_at": time.time(), "services": started}, indent=2
        )
    )
    _print_access_points(mode)
    print(f"  pidfile: {pidfile()}  (swarm-squad-ep2 status | swarm-squad-ep2 stop)\n")
    return 0 if ok else 1


def status() -> int:
    """Report the detached services. Exit code 0 when every recorded service is up."""
    record = read_pidfile()
    if not record:
        print(f"no detached services recorded ({pidfile()} missing)")
        for port in (SIM_API_PORT, CHAT_API_PORT):
            if _port_bound(port):
                print(
                    f"  note: port {port} is bound by a process not started with --detach"
                )
        return 1
    all_up = True
    for entry in record.get("services", []):
        alive = _pid_alive(int(entry["pid"]))
        bound = _port_bound(int(entry["port"]))
        state = "up" if alive and bound else ("starting" if alive else "down")
        all_up = all_up and alive and bound
        print(
            f"  {entry['name']:<22} pid {entry['pid']:<7} port {entry['port']:<5} {state}"
        )
    return 0 if all_up else 1


def stop(timeout: float = 5.0) -> int:
    """Terminate the detached services and remove the pidfile."""
    record = read_pidfile()
    if not record:
        print(f"nothing to stop ({pidfile()} missing)")
        return 0
    pids = [
        int(e["pid"]) for e in record.get("services", []) if _pid_alive(int(e["pid"]))
    ]
    if not pids:
        print("recorded services are no longer running; removing stale pidfile")
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGTERM)  # each child is its own session leader
        except ProcessLookupError:
            pass
        except PermissionError:
            os.kill(pid, signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline and any(_pid_alive(p) for p in pids):
        time.sleep(0.1)
    for pid in pids:
        if _pid_alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    for entry in record.get("services", []):
        print(f"[STOP] {entry['name']} (pid {entry['pid']})")
    try:
        pidfile().unlink()
    except FileNotFoundError:
        pass
    return 0


# ---- foreground ----------------------------------------------------------------


def launch(
    mode: ServiceMode = "dual", monitor: bool = True, detach: bool = False
) -> int:
    print("=" * 60)
    print("SWARM SQUAD EP2 STARTUP - The Digital Dialogue")
    print("=" * 60)
    check_qdrant()

    if detach:
        return launch_detached(mode)

    manager = ServiceManager()
    for service in _build_services(mode):
        manager.add(service)

    ok = manager.start_all()
    if not ok:
        print("\n[WARN] One or more services failed to start")

    _print_access_points(mode)

    if monitor:
        manager.monitor()
        manager.stop_all()

    return 0 if ok else 1


def main() -> None:
    raise SystemExit(launch(mode="dual", monitor=True))


if __name__ == "__main__":
    main()
