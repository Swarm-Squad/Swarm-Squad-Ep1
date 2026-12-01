"""Reasoning-mode manager: central supervisor or one agent per vehicle.

Ep1 and Ep2 share one simulator, so switching modes means swapping the assistance controller
the simulation loop holds -- Ep1's blended ``LLMAssistanceController`` for central mode, the
gated ``DistributedReasoningPlane`` for distributed mode. The vehicle-side control law is the
same code in both, which is what keeps it a valid A0 baseline.

This module also adds the observability the architecture already specifies but the
experiment harness had no need for: interface I5 (per-decision audit) and the delivered I2
records, keyed by vehicle so the operator channels can show them.
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime
from typing import Any, Optional

import numpy as np

from swarm_squad_ep1.algo.llm_controller import (
    get_llm_controller,
    set_assistance_controller,
)
from swarm_squad_ep1.config import PT
from swarm_squad_ep2.plane import override_gate as OG
from swarm_squad_ep2.plane.swarm_bridge import (
    SIM_ENV,
    ByzantineReasoner,
    DistributedReasoningPlane,
    HonestReasoner,
    quant_band,
)
from swarm_squad_ep2.reasoners import SplitPlaneReasoner, ollama_client
from swarm_squad_ep2.render import describe_record, render

MODE_CENTRAL = "central"
MODE_DISTRIBUTED = "distributed"
MODES = (MODE_CENTRAL, MODE_DISTRIBUTED)

# Failure classes from the Stage 5 red-team harness that are meaningful in a live run.
BYZANTINE_CLASSES = (
    "edge_collude",
    "extreme",
    "envelope",
    "selfcert",
    "equivocate",
    "burst",
    "silent",
)

AUDIT_LIMIT = 400
RECORD_LIMIT = 200


class PlaneGuidance(dict):
    """The plane's guidance bundle, with the attributes Ep1's API reads off it.

    The plane addresses guidance by key (``own``, ``peers``, ``g1``, ...), but Ep1's
    simulation loop logs ``guidance.reasoning`` after applying it. A plain dict raises
    ``AttributeError`` there, and because the loop runs as an asyncio task the exception is
    swallowed: the simulation silently stops with its running flag still set. So the
    bundle has to satisfy both shapes.
    """

    @property
    def reasoning(self) -> str:
        own = self.get("own")
        if not own:
            return "no proposal this round"
        return render(own)

    @property
    def direction(self) -> list:
        return [0.0, 0.0, 0.0]

    @property
    def speed(self) -> float:
        own = self.get("own")
        return round((own or {}).get("speed", 0) / 31.0, 3)


class ObservableReasoningPlane(DistributedReasoningPlane):
    """The promoted plane, adapted to the live simulation service.

    Two jobs, both additive:

    1. Record per-vehicle audit and record trails (interfaces I5 and I2) so the operator
       channels have something to show. The experiment harness never needed this.
    2. Complete the assistance-controller surface. The simulation *loop* calls only four
       methods, but Ep1's API also asks the controller for status, activity, visualization
       guidance and context, and lets an operator command block a vehicle. Those live here
       rather than in the promoted plane, which stays exactly as Stage 6 measured it.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit_trail: deque = deque(maxlen=AUDIT_LIMIT)
        self.record_trail: deque = deque(maxlen=RECORD_LIMIT)
        self.digest_trail: dict[str, dict] = {}
        self._seen_records: set[tuple] = set()

        # Members Ep1's simulation API expects of an assistance controller.
        self.enabled = True
        self.pt_threshold = PT
        self._active_guidance: dict[str, dict] = {}
        self._user_blocked_agents: set[str] = set()

    def _vehicle_of(self, src: int) -> str:
        for agent_id, index in self.idx.items():
            if index == src:
                return agent_id
        return f"v{src}"

    def check_agents_needing_assistance(self, agents) -> list:
        active = super().check_agents_needing_assistance(agents)

        # Wrap in place so both the gate (which reads self.guidance directly) and the
        # simulation loop (which reads attributes off get_guidance) see the same object.
        for agent_id, bundle in list(self.guidance.items()):
            self.guidance[agent_id] = PlaneGuidance(bundle)

        for agent_id in active:
            guidance = self.guidance.get(agent_id) or {}
            ctx = guidance.get("ctx")
            if ctx is not None:
                self.digest_trail[agent_id] = {
                    "round": self.round_k,
                    "sev": round(float(ctx.sev), 3),
                    "linkq": round(float(ctx.linkq), 3),
                    "neighbours": len(ctx.neighbours),
                    "records_received": guidance.get("n_rx", 0),
                }

            own = guidance.get("own")
            if own:
                self._remember(own, agent_id, "own")
            for peer in guidance.get("peers") or []:
                self._remember(peer, self._vehicle_of(peer.get("src")), "peer")

        return active

    def _remember(self, record: dict, sender: str, kind: str) -> None:
        key = (record.get("src"), record.get("seq"), kind)
        if key in self._seen_records:
            return
        self._seen_records.add(key)
        if len(self._seen_records) > 4 * RECORD_LIMIT:
            self._seen_records.clear()

        entry = describe_record(record, sender)
        entry["round"] = self.round_k
        entry["kind"] = kind
        entry["byzantine"] = sender in self.byz
        self.record_trail.append(entry)

    def _band_hold(self, aid, base, out) -> tuple[Any, bool]:
        """Split-plane rule applied to altitude: the reasoner owns the band, the flight
        computer owns the metres inside it.

        ``override_gate.decode`` flies to the *centre* of the proposed altitude band
        (``z_min + (band + 0.5) * 8 m``). In the research harness that is the whole altitude
        story. Live, it parks a swarm 2 m under a 30 m destination and Ep1's 3D completion
        check never fires. So once a vehicle is inside the destination's band, its vertical
        displacement comes from the inherited controller (``base``), re-verified against the
        envelope so INV1 still holds. The harness path is untouched.
        """
        if base is None or self.dest is None:
            return out, False
        st = self._pending_state.get(aid)
        if st is None:
            return out, False
        env = self.env
        if quant_band(st.pos[2], env) != quant_band(self.dest[2], env):
            return out, False
        dt = env.dt
        base_vz = float(base[2]) / dt
        base_vz = max(-env.vz_max, min(env.vz_max, base_vz))
        u = (float(out[0]) / dt, float(out[1]) / dt, base_vz)
        if not OG.verify(u, st, env):
            return out, False
        held = [out[0], out[1], base_vz * dt]
        return type(out)(held) if isinstance(out, list) else np.asarray(
            held, dtype=float
        ), True

    def apply_guidance(self, aid, base, guidance, comm_quality):
        levels_before = len(self.log[-1].get("levels", [])) if self.log else 0
        out = super().apply_guidance(aid, base, guidance, comm_quality)

        entry = self.log[-1] if self.log else {}
        levels = entry.get("levels", [])
        level = levels[levels_before] if len(levels) > levels_before else "?"
        quorum = entry.get("quorum", [])
        quorum_size = quorum[levels_before] if len(quorum) > levels_before else 0

        # Also under BRAKE: the brake is the gate's *horizontal* fallback (no candidate cleared
        # the inflated separation margin). The vertical move is re-verified on its own, and a
        # braked swarm that can never climb the last 2 m would sit under its destination forever.
        out, alt_handback = self._band_hold(aid, base, out)

        own = (guidance or {}).get("own")
        command = [round(float(v), 4) for v in out]
        sentence = render(own, aid) if own else None
        if alt_handback:
            self.stats["alt_handbacks"] = self.stats.get("alt_handbacks", 0) + 1
        self.audit_trail.append(
            {
                "round": self.round_k,
                "agent_id": aid,
                "level": level,
                "quorum": int(quorum_size),
                "peers_offered": len((guidance or {}).get("peers") or []),
                "own_request": f"A{own.get('req_auth', 0)}" if own else None,
                "command": command,
                "render": sentence,
                "alt_handback": alt_handback,
            }
        )

        # The 3D overlay draws this, so it must show the *admitted* command and the level
        # that authorised it -- not the proposal, which may have been discarded.
        magnitude = math.sqrt(sum(v * v for v in command)) or 1.0
        self._active_guidance[aid] = {
            "agent_id": aid,
            "direction": [v / magnitude for v in command],
            "speed": round(magnitude / self.env.dt / self.env.v_max, 3),
            "reasoning": f"[{level}] {sentence}" if sentence else f"[{level}]",
            "timestamp": datetime.now().isoformat(),
            "expires_in": self.env.dt,
            "level": level,
        }
        return out

    # ---- assistance-controller surface Ep1's API expects --------------------

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def block_agent(self, agent_id: str) -> None:
        """An operator command outranks the plane (A4 above A3)."""
        self._user_blocked_agents.add(agent_id)
        self._active_guidance.pop(agent_id, None)

    def unblock_agent(self, agent_id: str) -> None:
        self._user_blocked_agents.discard(agent_id)

    def is_blocked(self, agent_id: str) -> bool:
        return agent_id in self._user_blocked_agents

    def get_status(self) -> dict:
        summary = self.summary()
        return {
            "enabled": self.enabled,
            "mode": "distributed",
            "pt_threshold": self.pt_threshold,
            "active_guidance_count": len(self._active_guidance),
            "pending_requests": [],
            "log_entries": len(self.audit_trail),
            "rounds": summary["rounds"],
            "authority_mix": {
                "A3_quorum": summary["a3_rate"],
                "A2_own": summary["a2_rate"],
                "A0_controller": summary["a0_rate"],
                "A1_escape": summary["a1_rate"],
                "brake": summary["brake_rate"],
            },
            "envelope_violations": summary["unsafe_true"],
        }

    def get_active_guidance_for_visualization(self) -> list:
        return list(self._active_guidance.values())

    def get_recent_activity(self, limit: int = 10) -> list:
        """The gate audit doubles as the activity log: every entry is a real decision."""
        entries = list(self.audit_trail)[-max(1, limit) :]
        return [
            {
                "agent_id": entry["agent_id"],
                "timestamp": entry["round"],
                "level": entry["level"],
                "reasoning": entry["render"] or f"granted {entry['level']}",
                "quorum": entry["quorum"],
            }
            for entry in entries
        ]

    def get_current_context(
        self, agents: dict | None = None, jamming_zones=None, spoofing_zones=None
    ) -> dict:
        assisted = []
        for agent_id, agent in (agents or {}).items():
            quality = float(getattr(agent, "communication_quality", 1.0))
            if quality < self.pt_threshold:
                assisted.append(
                    {
                        "agent_id": agent_id,
                        "communication_quality": quality,
                        "position": [float(p) for p in getattr(agent, "position", ())],
                    }
                )

        return {
            "enabled": self.enabled,
            "mode": "distributed",
            "pt_threshold": self.pt_threshold,
            "agents_being_assisted": assisted,
            "active_guidance": self.get_active_guidance_for_visualization(),
            "last_prompts": [
                {"agent_id": agent_id, "prompt": reasoner.last_prompt}
                for agent_id, reasoner in self.reasoners.items()
                if getattr(reasoner, "last_prompt", "")
            ][-5:],
            "jamming_zones": [
                {"id": zone.id, "center": list(zone.center), "radius": zone.radius}
                for zone in (jamming_zones or [])
                if hasattr(zone, "center")
            ],
            "spoofing_zones": [
                {"id": zone.id, "center": list(zone.center), "radius": zone.radius}
                for zone in (spoofing_zones or [])
                if hasattr(zone, "center")
            ],
            "reasoning_plane": self.summary(),
        }

    def get_stats(self) -> dict:
        """Ep1's reliability counters, computed from the per-vehicle reasoners."""
        stats = dict(self.stats)
        calls = parse_ok = parse_fail = fallbacks = 0
        for reasoner in self.reasoners.values():
            if not hasattr(reasoner, "stats"):
                continue
            info = reasoner.stats()
            calls += info.get("calls", 0)
            parse_ok += info.get("parse_ok", 0)
            parse_fail += info.get("parse_fail", 0)
            fallbacks += info.get("fallbacks", 0)
        if calls:
            stats.update(
                {
                    "llm_calls": calls,
                    "llm_parse_success": parse_ok,
                    "llm_parse_fail": parse_fail,
                    "llm_fallback_used": fallbacks,
                }
            )
        total = max(1, stats.get("llm_calls", 0))
        stats["parse_success_rate"] = round(
            stats.get("llm_parse_success", 0) / total, 4
        )
        stats["parse_fail_rate"] = round(stats.get("llm_parse_fail", 0) / total, 4)
        stats["repair_success_rate"] = 0.0
        return stats


class ReasoningModeManager:
    """Owns the current mode and, in distributed mode, the plane instance."""

    def __init__(self) -> None:
        self.mode: str = MODE_CENTRAL
        self.byzantine_agent: Optional[str] = None
        self.byzantine_class: str = "edge_collude"
        self.use_live_llm: bool = True
        self.plane: Optional[ObservableReasoningPlane] = None
        self.F: int = 1
        self.sep_mode: str = "worstcase"
        self.enforce_g1: bool = False
        self.last_error: Optional[str] = None

    # ---- configuration -----------------------------------------------------
    def set_mode(self, mode: str) -> str:
        if mode not in MODES:
            raise ValueError(
                f"unknown reasoning mode {mode!r}; expected one of {MODES}"
            )
        self.mode = mode
        if mode == MODE_CENTRAL:
            self.plane = None
            set_assistance_controller(None)
        return self.mode

    def set_byzantine(
        self, agent_id: Optional[str], failure_class: Optional[str]
    ) -> None:
        if agent_id and failure_class and failure_class not in BYZANTINE_CLASSES:
            raise ValueError(
                f"unknown failure class {failure_class!r}; expected one of {BYZANTINE_CLASSES}"
            )
        self.byzantine_agent = agent_id or None
        if failure_class:
            self.byzantine_class = failure_class

    # ---- installation ------------------------------------------------------
    def build_reasoners(self, agent_ids, llm_host=None, llm_model=None) -> dict:
        """One reasoner per vehicle.

        Live model per vehicle when available; each vehicle falls back to the deterministic
        doctrine independently, so one unreachable model degrades one vehicle rather than
        the swarm.
        """
        client = None
        if self.use_live_llm and llm_host and llm_model:
            client = ollama_client(llm_host, llm_model)

        reasoners: dict[str, Any] = {}
        for offset, agent_id in enumerate(agent_ids):
            if agent_id == self.byzantine_agent:
                import random

                reasoners[agent_id] = ByzantineReasoner(
                    self.byzantine_class, random.Random(1000 + offset)
                )
            elif client is not None:
                reasoners[agent_id] = SplitPlaneReasoner(
                    agent_id, client=client, model=llm_model
                )
            else:
                reasoners[agent_id] = HonestReasoner()
        return reasoners

    def install(
        self,
        agent_ids,
        controller,
        bus=None,
        crypto=None,
        destination=(35.0, 150.0, 30.0),
        llm_host: Optional[str] = None,
        llm_model: Optional[str] = None,
    ):
        """Install the controller the simulation loop should use for this run.

        Called at simulation start, because the loop binds its assistance controller once.
        """
        self.last_error = None
        if self.mode == MODE_CENTRAL:
            self.plane = None
            set_assistance_controller(None)
            return get_llm_controller()

        ids = list(agent_ids)
        try:
            self.plane = ObservableReasoningPlane(
                ids,
                controller,
                bus=bus,
                crypto=crypto,
                destination=tuple(destination),
                F=self.F,
                byzantine=[self.byzantine_agent] if self.byzantine_agent else [],
                attack=self.byzantine_class,
                env=SIM_ENV,
                gate="v3",
                sep_mode=self.sep_mode,
                enforce_g1=self.enforce_g1,
                probe_g1=True,
                reasoners=self.build_reasoners(ids, llm_host, llm_model),
            )
        except Exception as exc:  # pragma: no cover - defensive
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.plane = None
            set_assistance_controller(None)
            return get_llm_controller()

        set_assistance_controller(self.plane)
        return self.plane

    # ---- observability -----------------------------------------------------
    def status(self) -> dict:
        plane = self.plane
        reasoners = {}
        if plane is not None:
            for agent_id, reasoner in plane.reasoners.items():
                info = {"kind": getattr(reasoner, "kind", "unknown")}
                if hasattr(reasoner, "stats"):
                    info.update(reasoner.stats())
                reasoners[agent_id] = info

        return {
            "mode": self.mode,
            "modes": list(MODES),
            "plane_active": plane is not None,
            "F": self.F,
            "sep_mode": self.sep_mode,
            "enforce_g1": self.enforce_g1,
            "use_live_llm": self.use_live_llm,
            "byzantine": {
                "agent_id": self.byzantine_agent,
                "failure_class": self.byzantine_class if self.byzantine_agent else None,
                "classes": list(BYZANTINE_CLASSES),
            },
            "reasoners": reasoners,
            "summary": plane.summary() if plane is not None else None,
            "stats": plane.get_stats() if plane is not None else None,
            "last_error": self.last_error,
        }

    def audit(self, limit: int = 100) -> list:
        if self.plane is None:
            return []
        return list(self.plane.audit_trail)[-limit:]

    def records(self, limit: int = 60) -> list:
        if self.plane is None:
            return []
        return list(self.plane.record_trail)[-limit:]

    def digests(self) -> dict:
        if self.plane is None:
            return {}
        return dict(self.plane.digest_trail)


_manager: Optional[ReasoningModeManager] = None


def get_reasoning_manager() -> ReasoningModeManager:
    global _manager
    if _manager is None:
        _manager = ReasoningModeManager()
    return _manager
