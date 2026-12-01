# System overview

One simulator, two packages. `swarm_squad_ep1` owns the **vehicle plane**: agents, formation
control, path planning, the V2V channel, the MAVLink bus, jamming and spoofing, crypto, and a single
supervisory LLM whose advice is blended into the controller. `swarm_squad_ep2` depends on it and
adds the **reasoning plane**: one reasoning agent per vehicle, a deterministic admission gate, and
the room-based dashboard. Ep2 never modifies Ep1's control law; that is what keeps Ep1 a valid
baseline for Ep2's measurements.

## Processes

Both apps launch the same two services, so run one app at a time.

| service    | port    | Ep1                                                                 | Ep2                                                                                                       |
| ---------- | ------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| simulation | `:5001` | `swarm_squad_ep1.simulation.api` — state, loop, algorithms, threats | the same app with Ep2 routes added: reasoning mode, plane observability, room events                      |
| dashboard  | `:5000` | `swarm_squad_ep1.chat.app` — GUI assets, proxies, MCP chat          | `swarm_squad_ep2.gui_api` — the Digital Dialogue shell, with Ep1's app mounted beneath it as the fallback |

```mermaid
flowchart LR
    browser["Browser"] -->|"HTTP + WebSocket"| gui["Dashboard :5000"]
    gui -->|"proxy, relay"| sim["Simulation :5001"]
    script["Python script"] -->|"SwarmSquadClient"| sim
    harness["swarm-squad-ep2 research"] -->|"in-process"| plane
    subgraph simProc [simulation process]
        sim --> loop["run_simulation_loop"]
        loop --> controller["UnifiedController (L1)"]
        loop --> assist["assistance controller"]
        assist -.->|"central"| supervisor["LLMAssistanceController"]
        assist -.->|"distributed"| plane["DistributedReasoningPlane (L3 + L2)"]
        plane --> rooms["RoomEventSource"]
    end
```

The assistance controller is the **seam** between the two episodes. The loop calls one object
through a fixed method set; `set_assistance_controller()` in `swarm_squad_ep1.algo.llm_controller`
swaps which object that is. Central mode installs Ep1's supervisor; distributed mode installs the
plane. Nothing else in the loop changes.

## One step of the loop

```
broadcast → sign → spoof → packet loss → crypto filter → perceive
  → controller.compute_commands (formation + destination + avoidance; swarm-centre A* off-thread)
  → assistance controller (central: blend; distributed: reasoners → exchange → aggregate → gate)
  → apply commands → update jamming status → metrics → pace to speed
```

Integration step `SIM_DT = 0.5 s`, the same value the headless harness and every published
measurement use. Pacing is separate: the loop sleeps to `UPDATE_FREQ` scaled by the speed control,
so `max` runs flat out with identical physics.

## Package layout

```
src/
  swarm_squad_ep1/
    algo/         controller, formation, path planning, V2V channel, MAVLink, spoofing, crypto,
                  llm_controller (the seam)
    simulation/   api (state + loop + endpoints), agents
    chat/         dashboard app, MCP tools, LLM client
    gui/static/   Ep1 page and the JS engines Ep2 reuses (scene3d, app, chat)
    research/     headless runner, scenarios, experiment matrices, plots
    client.py     SwarmSquadClient
  swarm_squad_ep2/
    plane/        override_gate (L2), aggregation, swarm_bridge (the plane) — the promoted research code
    reasoners.py  split-plane per-vehicle reasoner, live model off the control loop, doctrine fallback
    reasoning.py  mode manager; ObservableReasoningPlane adds audit/record trails and the full
                  assistance-controller surface
    rooms.py      RoomEventSource — one event synthesizer for the rooms
    render.py     packed record → English sentence (R2 → R3)
    sim_api.py    Ep2 routes on the Ep1 simulation app, /rooms/events, /ws/rooms
    gui_api.py    the Digital Dialogue shell, proxies, socket relay
    research/     demo, red-team, document generators (`swarm-squad-ep2 research`)
    gui/static/   the three-tab page and ep2.js
```

## Where each concern is decided

| concern                              | where                                                      |
| ------------------------------------ | ---------------------------------------------------------- |
| what a threat must observably do     | [`threat-behaviors.md`](threat-behaviors.md) and its tests |
| the words Ep2 uses                   | [`../domain/CONTEXT.md`](../domain/CONTEXT.md)             |
| why Ep2 is shaped this way           | [`../domain/adr/`](../domain/adr/)                         |
| the design and the numbers behind it | [`../research/README.md`](../research/README.md)           |
| every CLI command                    | `swarm-squad-ep1 --help`, `swarm-squad-ep2 --help`         |
