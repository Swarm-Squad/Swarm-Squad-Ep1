# Getting started

## Install once

```bash
uv sync --extra dev
cp .env.example .env
docker compose up -d      # Qdrant, used by the chat's retrieval
ollama serve              # keep running; the LLMs talk to it
```

Python 3.11+, [uv](https://github.com/astral-sh/uv), Docker and [Ollama](https://ollama.com) are the
prerequisites. If Ollama runs elsewhere, set `OLLAMA_HOST` in `.env`. Without Ollama everything
still runs: the central supervisor falls back to a deterministic escape and the Ep2 reasoners fall
back to the deterministic doctrine — the vehicles never wait on a model.

## Run

Both apps start a simulation service on `:5001` and a dashboard on `:5000`, so run one at a time.

```bash
uv run swarm-squad-ep1    # Episode I  - one supervisory LLM, advice blended
uv run swarm-squad-ep2    # Episode II - one reasoning agent per vehicle, proposals admitted
```

Open `http://localhost:5000`. Both commands run in the foreground until Ctrl+C. To keep Ep2
running after the shell closes:

```bash
uv run swarm-squad-ep2 services --detach   # logs in .swarm-squad/, pids in .swarm-squad/ep2.pid
uv run swarm-squad-ep2 status
uv run swarm-squad-ep2 stop
```

## Where next

- **Ep2 dashboard** (tabs, rooms, speed, central-versus-distributed switch):
  [`guide/digital-dialogue.md`](guide/digital-dialogue.md)
- **Ep1 in the browser, no code:** [`guide/getting-started-gui.md`](guide/getting-started-gui.md)
- **Ep1 from Python scripts:** [`guide/getting-started-python.md`](guide/getting-started-python.md)
- **Something looks wrong:** [`guide/troubleshooting.md`](guide/troubleshooting.md)

The full map of documents is [`README.md`](README.md).

## What a default run looks like

The default scene (`.env.example`) is seven vehicles, one **`low_jam`** zone of radius 20 m at
`(-5, 70, 10)` on the transit path, destination `(35, 150, 30)`. With LLM assistance on and the
speed set to `max`, measured on the live service:

| Reasoning mode                  | Separation clause           | Steps to destination   | Outcome                        |
| ------------------------------- | --------------------------- | ---------------------- | ------------------------------ |
| Central (Ep1 supervisor)        | n/a                         | 2405                   | completes                      |
| Distributed, doctrine reasoners | `static` (Stage 4 clause)   | 1541                   | completes                      |
| Distributed, doctrine reasoners | `worstcase` (default, S6-4) | reaches 1.2 m in ~3400 | brake-locks at the destination |

The last row is the Stage 6 liveness cost of the sound separation clause: once the formation
tightens, pairs closer than `d_min + v_max·dt = 1.15 m` cannot admit any command and brake. The
swarm has arrived by any practical reading; Ep1's completion check (`centroid < 1 m`) is what does not
fire. Switch the clause in the Reasoning section of the dashboard if you want the run to end on its own.

Two things that are measured behaviour, not bugs in your setup:

- **The `high_jam` stall.** With a `high_jam` zone on the path (Stage 6's C1 arm, not the default
  scene) the inherited controller makes almost no progress: it will not trade link quality for
  distance at the jamming boundary. That is the reason Ep2 exists.
- **The brake at the destination** described above.

See the honest-limits section of [`domain/CONTEXT.md`](domain/CONTEXT.md).
