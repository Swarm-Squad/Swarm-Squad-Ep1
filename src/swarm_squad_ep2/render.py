"""R2 -> R3: render a packed proposal record as one English sentence.

The reasoning plane carries **no strings** (message_interface.md sec 10): interpretability is
reconstructed at the operator interface from a codebook that is identical on every vehicle.
So the operator always reads a sentence, and the sentence is always exactly what the peers
saw. That is why the audit log stores the record and derives the render, never the reverse.
"""

from __future__ import annotations

from swarm_squad_ep2.plane.swarm_bridge import INTENT, RATIONALE

# Reverse the codebooks the plane encodes with.
_INTENT_NAME = {code: name for name, code in INTENT.items()}
_RATIONALE_NAME = {code: name for name, code in RATIONALE.items()}

INTENT_PHRASE = {
    "hold": "hold position",
    "maintain_formation": "maintain formation",
    "formation_break": "break formation",
    "rejoin_formation": "rejoin formation",
    "egress_bearing": "egress",
    "egress_tangent": "egress on the tangent",
    "ingress_bearing": "ingress",
    "altitude_change": "change altitude",
    "speed_change": "change speed",
    "waypoint_bias": "bias the waypoint",
    "report_only": "report only",
    "declare_degraded": "declare itself degraded",
    "suspect_peer": "suspect a peer",
    "null": "keep alive",
}

# A rationale entry is a *reason*, never an instruction (message_interface.md sec 4).
RATIONALE_PHRASE = {
    "clear": "links clear, proceeding on doctrine",
    "jam_egress": "inside jamming zone, peer unreachable, formation degrading",
    "formation_hold": "formation nominal, holding station",
    "degraded": "own link degraded, reduced confidence",
}

BEARING_UNITS = 512
SPEED_UNITS = 31
SEV_UNITS = 15


def intent_name(record: dict) -> str:
    return _INTENT_NAME.get(record.get("intent"), "unclassified")


def bearing_degrees(record: dict) -> float:
    return round(record.get("bearing", 0) * 360.0 / BEARING_UNITS, 1)


def speed_fraction(record: dict) -> float:
    return round(record.get("speed", 0) / SPEED_UNITS, 2)


def severity(record: dict) -> float:
    return round(record.get("sev", 0) / SEV_UNITS, 2)


def link_quality(record: dict) -> float:
    return round(record.get("linkq", 0) / SEV_UNITS, 2)


def requested_level(record: dict) -> str:
    """``req_auth`` is 2 bits: 0 = A0 .. 3 = A3. A4 is not representable."""
    return f"A{record.get('req_auth', 0)}"


def render(record: dict, sender: str | None = None) -> str:
    """One sentence, in the shape of the worked example in message_interface.md sec 4."""
    if not record:
        return "(no record)"

    who = sender or f"V{record.get('src', '?')}"
    action = INTENT_PHRASE.get(intent_name(record), intent_name(record))
    reason = RATIONALE_PHRASE.get(
        _RATIONALE_NAME.get(record.get("rationale")), "reason not in codebook"
    )

    return (
        f"{who} (sev {severity(record):.2f}, link {link_quality(record):.2f}): "
        f"{action} on {bearing_degrees(record):.1f}° at {speed_fraction(record):.2f} v_max, "
        f"band {record.get('alt_band', 0)}, hold {record.get('ttl', 0)} rounds. "
        f"{reason[:1].upper()}{reason[1:]}. Requests {requested_level(record)}."
    )


def describe_record(record: dict, sender: str | None = None) -> dict:
    """Record plus its render, for the API and the operator channels."""
    return {
        "src": record.get("src"),
        "sender": sender,
        "seq": record.get("seq"),
        "intent": intent_name(record),
        "bearing_deg": bearing_degrees(record),
        "speed_frac": speed_fraction(record),
        "alt_band": record.get("alt_band"),
        "sev": severity(record),
        "linkq": link_quality(record),
        "req_auth": requested_level(record),
        "ttl": record.get("ttl"),
        "render": render(record, sender),
    }
