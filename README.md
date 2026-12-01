<div align="center">
<a href="https://github.com/Sang-Buster/Swarm-Squad"><img src="https://raw.githubusercontent.com/Swarm-Squad/Swarm-Squad-Ep1/refs/heads/2d-sim/lib/img/banner.png" /></a>
<h1>Swarm Squad: Episode I – Surviving the Jam</h1>
<h6><small>A 3D web simulation platform combining behavior-based formation control with LLM-powered decision making for autonomous multi-agent systems.</small></h6>
<p><b>#Unmanned Aerial Vehicles &emsp; #Multi-agent Systems &emsp; #LLM Integration<br/>#3D Simulation &emsp; #Communication-aware &emsp; #Formation Control</b></p>
</div>

<h2 align="center">🔬 Research Evolution</h2>

<img src="https://raw.githubusercontent.com/Swarm-Squad/Swarm-Squad-Ep1/refs/heads/main/docs/img/gui.png" width="100%" />

- 🛸 **Low-Level Controller:** UAV agents with 3D formation control, path planning, and a V2V communication model<br/>
- 🤖 **High-Level Controller:** LLM chat agents that read live telemetry and issue strategic guidance through tools<br/>
- 🎯 **Goal:** Enable swarm resilience and mission completion under jamming, spoofing, and 3D obstacles

<h2 align="center">🧠 Episode II — The Digital Dialogue</h2>

Episode I puts **one** LLM supervisor above the swarm and blends its advice into the controller.
Episode II gives **every vehicle its own reasoning agent**, admits their proposals through a
deterministic gate, and shows the whole conversation as rooms:

> Ep1: the LLM is a **supervisor whose advice is blended**.
> Ep2: the LLM is a **proposer whose advice is admitted**.

```bash
uv run swarm-squad-ep2                                   # dashboard :5000, simulation :5001
uv run swarm-squad-ep2 research demo --n 5 --arm distributed --byzantine agent3
uv run swarm-squad-ep2 research redteam                  # Stage 5 failure classes vs the gate
```

The dashboard has three tabs. **Simulation** — the 3D scene and only the knobs that decide a run,
including the central-versus-distributed switch and a speed control. **Dialogue** — rooms grouped
by participant: one per vehicle, one per LLM, one per vehicle-LLM pair, plus the swarm-level
`#reasoning-plane`, `#gate-audit` and `#operator` (the only room that accepts input), streamed over
a WebSocket. **Analysis** — every read-only readout.

Ep2 depends on Ep1 and never modifies its control law — that is what keeps the Ep1 controller a
valid baseline. `swarm-squad-ep1` keeps its own GUI.

- Dashboard guide: `docs/guide/digital-dialogue.md`
- Design and measurements: `docs/research/`
- Experiment comparison: `experiment-results.md`
- Vocabulary: `docs/domain/CONTEXT.md` · Decisions: `docs/domain/adr/`

<h2 align="center">🚀 Getting Started</h2>

It is recommended to use [uv](https://docs.astral.sh/uv/getting-started/installation/) to create a virtual environment and install the following package.

```bash
uv pip install swarm-squad-ep1
```

To run the application, simply type:

```bash
swarm-squad-ep1
# or
swarm-squad-ep1 --help
```

Access points:

- GUI: `http://localhost:5000`
- Simulation API: `http://localhost:5001`

<div align="center">
  <h2>🛠️ Development Installation</h2>
</div>

1. **Clone the repository and navigate to project folder:**

   ```bash
   git clone https://github.com/Swarm-Squad/Swarm-Squad-Ep1
   cd Swarm-Squad-Ep1
   ```

2. **Install uv first:**

   ```bash
   # macOS/Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   ```bash
   # Windows
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

3. **Install the required packages:**
   **Option 1 (recommended):** Synchronizes environment with dependencies in pyproject.toml and uv.lock

   ```bash
   uv sync --extra dev
   source .venv/bin/activate # .venv\Scripts\activate for Windows
   cp .env.example .env
   ```

   **Option 2 (manual):** Manual editable installation without referencing lockfile

   ```bash
   uv venv --python 3.11 # Create virtual environment
   source .venv/bin/activate # .venv\Scripts\activate for Windows
   uv pip install -e ".[dev]"
   cp .env.example .env
   ```

4. **Start local dependencies** (Qdrant via Docker, plus Ollama for chat):

   ```bash
   docker compose up -d
   ollama serve
   ```

<div align="center">
  <h2>👨‍💻 Development Setup</h2>
</div>

1. **Install git hooks:**

   ```bash
   pre-commit install --install-hooks
   ```

   These hooks perform different checks at various stages:

   - `commit-msg`: Ensures commit messages follow the conventional format
   - `pre-commit`: Runs Ruff linting and formatting checks before each commit
   - `pre-push`: Performs final validation before pushing to remote

2. **Code Linting & Formatting:**

   ```bash
   ruff check --fix
   ruff check --select I --fix
   ruff format
   ```

3. **Run the application:**

   ```bash
   uv run swarm-squad-ep1
   ```

   Other useful commands:

   ```bash
   uv run swarm-squad-ep1 gui
   uv run swarm-squad-ep1 services --simulation-only
   uv run swarm-squad-ep1 services --chat-only
   uv run swarm-squad-ep1 research list
   uv run swarm-squad-ep1 research smoke
   uv run pytest -q
   ```

   Script-driven control:

   ```python
   from swarm_squad_ep1.client import SwarmSquadClient

   client = SwarmSquadClient()
   client.reset_simulation()
   client.set_algorithm(formation="communication_aware", path_algorithm="astar")
   client.add_jamming_zone(center=(12, 45, 10), radius=16, jam_type="low_jam")
   client.start_simulation()
   ```

<h2 align="center">📁 File Tree</h2>

Three folders. Code in `src/`, its tests in `tests/`, everything written for people in `docs/`.

```
📂Swarm-Squad
 ┣ 📂docs
 ┃ ┣ 📄README.md                      // index — one pointer per branch
 ┃ ┣ 📄getting-started.md
 ┃ ┣ 📂guide                          // running and scripting: GUI, Python, CLI, client API, examples/
 ┃ ┣ 📂concepts                       // system overview, threat model, observable threat behaviors
 ┃ ┣ 📂domain                         // CONTEXT.md vocabulary + ADRs
 ┃ ┣ 📂research                       // Stage 1-6 specs, measured results, figures
 ┃ ┗ 📂teaching                       // assignment tracks, teacher manuals, slides
 ┣ 📂src
 ┃ ┣ 📦swarm_squad_ep1                // Episode I: vehicle plane, threats, crypto, one supervisor
 ┃ ┃ ┣ 📂algo                             // controller, formation, path planning, V2V, MAVLink, spoofing, crypto
 ┃ ┃ ┣ 📂simulation                       // state, loop, API
 ┃ ┃ ┣ 📂chat                             // dashboard app, MCP tools
 ┃ ┃ ┣ 📂gui/static                       // Ep1 page + the JS engines Ep2 reuses
 ┃ ┃ ┣ 📂research                         // headless harness (E1-E6)
 ┃ ┃ ┗ 📄client.py · cli.py · runtime.py
 ┃ ┗ 📦swarm_squad_ep2                // Episode II: The Digital Dialogue (depends on Ep1)
 ┃   ┣ 📂plane                            // gate, aggregation, bridge — the promoted research code
 ┃   ┣ 📂research                         // demo, red-team, doc generators (`research` subcommand)
 ┃   ┣ 📂gui/static                       // three-tab page + ep2.js
 ┃   ┗ 📄reasoners.py · reasoning.py · rooms.py · render.py · sim_api.py · gui_api.py
 ┣ 📂tests                            // every threat clause, gate property, API and GUI contract
 ┣ 📄docker-compose.yml               // Qdrant
 ┣ 📄pyproject.toml · uv.lock · .python-version · .pre-commit-config.yaml
 ┗ 📄README.md
```

📚 Start with `docs/README.md`.
