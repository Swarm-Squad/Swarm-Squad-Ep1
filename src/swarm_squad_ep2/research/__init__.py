"""The paper harness: runnable Stage 4-6 experiments and the generators for their documents.

Specs, measured results and figures live under ``docs/research/`` in the repository; this
package holds the code that produces and reproduces them. Everything here imports the
promoted plane from ``swarm_squad_ep2.plane``, so the harness and the product run one
implementation.

Reach it through ``swarm-squad-ep2 research --help``.
"""

from __future__ import annotations

import os
from pathlib import Path


def research_root() -> Path:
    """``docs/research`` in a source checkout; override with ``SWARM_SQUAD_RESEARCH_DIR``.

    The generators rewrite committed documents in place, so they need the checkout, not an
    installed wheel.
    """
    override = os.environ.get("SWARM_SQUAD_RESEARCH_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / "docs" / "research"


def results_dir() -> Path:
    return research_root() / "results"


def docs_dir() -> Path:
    return research_root()
