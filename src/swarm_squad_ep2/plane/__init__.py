"""The distributed reasoning plane (G_r): one reasoning agent per vehicle.

The Stage 2-6 design and the measurements that produced it are in ``docs/research/``;
``docs/domain/CONTEXT.md`` is the vocabulary. The harness that reproduces those numbers is
``swarm_squad_ep2.research`` and imports this package, so there is one implementation.

The plane presents the four-method interface of Ep1's ``LLMAssistanceController``
(``check_agents_needing_assistance``, ``request_guidance``, ``get_guidance``,
``apply_guidance``), so it drops into the inherited simulation loop with the vehicle-side
control law untouched. That is what keeps Ep1's controller a valid A0 baseline.
"""

from swarm_squad_ep2.plane import aggregation, override_gate, swarm_bridge
from swarm_squad_ep2.plane.override_gate import Envelope, State, pack, unpack
from swarm_squad_ep2.plane.swarm_bridge import (
    SIM_ENV,
    ByzantineReasoner,
    Context,
    DistributedReasoningPlane,
    HonestReasoner,
    LLMReasoner,
    gate_v3,
    make_record,
    run_distributed,
    wire_valid,
)

__all__ = [
    "aggregation",
    "override_gate",
    "swarm_bridge",
    "Envelope",
    "State",
    "pack",
    "unpack",
    "SIM_ENV",
    "ByzantineReasoner",
    "Context",
    "DistributedReasoningPlane",
    "HonestReasoner",
    "LLMReasoner",
    "gate_v3",
    "make_record",
    "run_distributed",
    "wire_valid",
]
