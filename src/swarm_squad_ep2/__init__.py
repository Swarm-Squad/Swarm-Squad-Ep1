"""Swarm Squad: Episode II — distributed reasoning plane.

Ep2 runs one reasoning agent per vehicle and admits their proposals through a deterministic
gate, in place of Ep1's single supervisory LLM whose advice is blended into the controller.

    Ep1: the LLM is a supervisor whose advice is blended.
    Ep2: the LLM is a proposer whose advice is admitted.

Both modes are selectable at runtime so they can be compared on one simulator. Ep2 depends
on ``swarm_squad_ep1`` for the vehicle plane (controller, V2V channel, MAVLink bus, crypto,
threat model) and never modifies it.

See ``docs/domain/CONTEXT.md`` for the vocabulary and ``docs/domain/adr/`` for the
decisions.
"""

__version__ = "0.1.0"
