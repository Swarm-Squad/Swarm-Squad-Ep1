# Swarm Squad documentation

Two packages, one simulator. **Ep2 — The Digital Dialogue** is the current system: every vehicle
has its own reasoning agent, and a deterministic gate admits their proposals. **Ep1** stays as the
legacy vehicle plane and the single supervisory LLM whose advice is blended into the controller.
New work goes to Ep2. Ep1 remains runnable, and its control law is the baseline Ep2 does not change.

Start at [`getting-started.md`](getting-started.md). Everything else is one hop from here.

| you want to                                                 | read                                                                                                                                                                                                             |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| run either app for the first time                           | [`getting-started.md`](getting-started.md)                                                                                                                                                                       |
| drive the Ep2 dashboard: tabs, rooms, speed, reasoning mode | [`guide/digital-dialogue.md`](guide/digital-dialogue.md)                                                                                                                                                         |
| learn from the Ep1 GUI without code                         | [`guide/getting-started-gui.md`](guide/getting-started-gui.md)                                                                                                                                                   |
| script the simulator from Python                            | [`guide/getting-started-python.md`](guide/getting-started-python.md), then [`guide/client-api-reference.md`](guide/client-api-reference.md) and [`guide/script-customization.md`](guide/script-customization.md) |
| know what each CLI command launches                         | [`guide/runtime-and-cli.md`](guide/runtime-and-cli.md)                                                                                                                                                           |
| run headless experiments and plots                          | [`guide/research-harness.md`](guide/research-harness.md)                                                                                                                                                         |
| fix something that is not working                           | [`guide/troubleshooting.md`](guide/troubleshooting.md)                                                                                                                                                           |
| understand the moving parts                                 | [`concepts/system-overview.md`](concepts/system-overview.md)                                                                                                                                                     |
| understand the threats and countermeasures                  | [`concepts/algorithms-and-threat-model.md`](concepts/algorithms-and-threat-model.md), then what each must **observably do** in [`concepts/threat-behaviors.md`](concepts/threat-behaviors.md)                    |
| understand the V2V channel model                            | [`concepts/communication_model_research.md`](concepts/communication_model_research.md)                                                                                                                           |
| use the right words for Ep2                                 | [`domain/CONTEXT.md`](domain/CONTEXT.md) — if code or a draft disagrees with it, this file wins                                                                                                                  |
| know why a decision was made                                | [`domain/adr/`](domain/adr/)                                                                                                                                                                                     |
| read the research that defines Ep2, with its measurements   | [`research/README.md`](research/README.md)                                                                                                                                                                       |
| teach with it                                               | [`teaching/`](teaching/) — GUI and Python assignment tracks with teacher manuals, plus [`teaching/slides/index.html`](teaching/slides/index.html)                                                                |

Runnable sample scripts live in [`guide/examples/`](guide/examples/).

Two things live outside this folder on purpose: the code (`src/`, with `--help` on both CLIs) and
the tests (`tests/`, where every acceptance criterion in `concepts/threat-behaviors.md` has a
failing-if-broken test). Neither is restated here.
