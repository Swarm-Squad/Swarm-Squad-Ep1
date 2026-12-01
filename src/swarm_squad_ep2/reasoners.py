"""Per-vehicle reasoning agents (L3) for the live simulator.

Implements the split-plane rule that Stage 6 measured into existence
(``integration_spec.md`` sec 6.5, ADR 002): the reasoning agent owns the **discrete**
fields, the flight computer owns the **continuous** ones.

The negative result this encodes: asked to compute the swarm centroid, an ``atan2`` and a
severity-scaled veer, a real model was off by a median of 35.9 degrees and landed inside the
consistency tolerance in only 27% of contexts -- proposals that could never aggregate. Given
the base bearing from the vehicle's own state estimator and asked only for the discrete
decision, the same model landed inside the tolerance in 100% of contexts.

So the model is never asked for geometry here. It chooses intent and requested authority;
everything numeric is filled in locally.
"""

from __future__ import annotations

import json
import re
import threading

from swarm_squad_ep2.plane.swarm_bridge import (
    INTENT as INTENT_CODE,
)
from swarm_squad_ep2.plane.swarm_bridge import Context, HonestReasoner

# One discrete decision per reasoning round, not one per control step. The architecture
# puts L3 at 1/dt (0.2-2 Hz) and L1 at control rate, so re-asking the model every step
# would be both wrong and unaffordable.
DEFAULT_DECISION_PERIOD = 20

# The discrete choices the reasoner is allowed to make. Anything else is out of codebook and
# would be capped at A2 by the gate anyway.
ALLOWED_INTENTS = ("maintain_formation", "egress_bearing", "hold")

SYSTEM_PROMPT = (
    "You are the reasoning agent of one UAV in a small swarm flying to a shared destination "
    "through a jamming zone. Your flight computer has already computed the heading, speed "
    "and altitude for you: do NOT compute or output any geometry.\n"
    "Decide only two things and reply with ONE line of JSON, nothing else:\n"
    '  {"i": "<intent>", "r": <authority>}\n'
    f"  i  one of {'|'.join(ALLOWED_INTENTS)}\n"
    "  r  the authority you request: 1 = advisory, 3 = override.\n"
    "Request 3 only if your link is degraded enough that the formation controller alone "
    "cannot get you out. If the flight computer is already holding a goal bearing, "
    "that hold stays; you cannot cancel it."
)


class SplitPlaneReasoner:
    """One live model per vehicle, discrete fields only, deterministic fallback beneath.

    Inference runs off the control loop. Rule R1 of the architecture is that L1 never waits
    on L3, and the degradation ladder says a slow reasoner drops its own proposal rather
    than stalling the vehicle -- so the model is asked in a background thread and the
    vehicle flies the doctrine until an answer arrives. A vehicle whose model is slow,
    unreachable or incoherent degrades on its own; no other vehicle is affected.
    """

    kind = "llm"

    def __init__(
        self,
        agent_id: str,
        client=None,
        model: str | None = None,
        fallback: HonestReasoner | None = None,
        sev_trigger: float = 0.35,
        decision_period: int = DEFAULT_DECISION_PERIOD,
        blocking: bool = False,
        constrain_authority: bool = True,
    ):
        self.agent_id = agent_id
        self.client = client
        self.model = model
        self.fallback = fallback or HonestReasoner(sev_trigger=sev_trigger)
        self.decision_period = max(1, int(decision_period))
        self.blocking = blocking
        # The pre-registered TVT follow-on leaves the authority bit to the model.
        # The default keeps the severity rule Stage 6 measured.
        self.constrain_authority = constrain_authority

        self.calls = 0
        self.parse_ok = 0
        self.parse_fail = 0
        self.fallbacks = 0
        self.last_prompt = ""
        self.last_reply = ""
        self.last_source = "fallback"

        self._decision: tuple[str, int] | None = None
        self._decision_round = -(10**9)
        self._inflight: threading.Thread | None = None
        self._lock = threading.Lock()

    # -- the continuous half: computed locally, never asked of the model ----------
    def flight_computer(self, ctx: Context) -> dict:
        """The record the doctrine would emit. Supplies every numeric field."""
        return self.fallback.propose(ctx)

    def user_prompt(self, ctx: Context, base: dict) -> str:
        from swarm_squad_ep2.render import bearing_degrees

        nearest = (
            min(
                (
                    ((ctx.pos[0] - q[0]) ** 2 + (ctx.pos[1] - q[1]) ** 2) ** 0.5
                    for q in ctx.neighbours
                ),
                default=float("nan"),
            )
            if ctx.neighbours
            else float("nan")
        )
        return (
            f"Round {ctx.round_k}. Jamming severity {ctx.sev:.2f} of 1. "
            f"Link quality {ctx.linkq:.2f} of 1. "
            f"{len(ctx.neighbours)} neighbours in sight"
            + (f", nearest at {nearest:.0f} m. " if ctx.neighbours else ". ")
            + f"Flight computer proposes heading {bearing_degrees(base):.0f}° "
            f"at {base['speed'] / 31:.2f} v_max, altitude band {base['alt_band']}. "
            "Choose intent and requested authority."
        )

    def parse(self, text: str) -> tuple[str | None, int | None]:
        match = re.search(r"\{.*\}", text or "", re.S)
        if not match:
            return None, None
        try:
            payload = json.loads(match.group(0))
            intent = str(payload["i"]).strip()
            if intent not in ALLOWED_INTENTS:
                return None, None
            requested = int(payload["r"])
            return intent, (3 if requested >= 3 else 1)
        except (KeyError, TypeError, ValueError):
            return None, None

    def _ask(self, prompt: str) -> None:
        """Fetch one discrete decision. Runs off the control loop."""
        self.calls += 1
        try:
            reply = self.client(SYSTEM_PROMPT, prompt) or ""
        except Exception:
            self.last_reply = "(model unavailable)"
            self.parse_fail += 1
            with self._lock:
                self._inflight = None
            return

        self.last_reply = reply
        intent, requested = self.parse(reply)
        with self._lock:
            if intent is None:
                self.parse_fail += 1
            else:
                self.parse_ok += 1
                self._decision = (intent, requested)
            self._inflight = None

    def propose(self, ctx: Context) -> dict:
        base = self.flight_computer(ctx)
        if self.client is None:
            self.fallbacks += 1
            self.last_source = "fallback"
            return base

        stale = ctx.round_k - self._decision_round >= self.decision_period
        with self._lock:
            busy = self._inflight is not None
        if stale and not busy:
            self.last_prompt = self.user_prompt(ctx, base)
            self._decision_round = ctx.round_k
            if self.blocking:
                self._ask(self.last_prompt)
            else:
                thread = threading.Thread(
                    target=self._ask, args=(self.last_prompt,), daemon=True
                )
                with self._lock:
                    self._inflight = thread
                thread.start()

        with self._lock:
            decision = self._decision
        if decision is None:
            # No answer yet: fly the doctrine rather than wait (R1).
            self.fallbacks += 1
            self.last_source = "fallback"
            return base

        intent, requested = decision
        self.last_source = "llm"
        # Continuous fields stay exactly as the flight computer set them, and the rationale
        # stays the evidence-derived one: a rationale is a *reason*, so inferring it from
        # the chosen intent would let the audit log claim jamming that was never sensed.
        # The hold that goes around a block is ingress_bearing. The model has no such
        # choice, and replacing it with egress deletes the only command that finishes.
        # Authority 3 is the flight computer's severity rule. A model that asks for an
        # override on every step must not outrank a record that only requested advisory.
        record = dict(base)
        if base["intent"] != INTENT_CODE["ingress_bearing"]:
            record["intent"] = INTENT_CODE[intent]
        if self.constrain_authority:
            record["req_auth"] = 3 if requested >= 3 and base["req_auth"] >= 3 else 1
        else:
            record["req_auth"] = 3 if requested >= 3 else 1
        record["seq"] = ctx.round_k % 64
        return record

    def stats(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "calls": self.calls,
            "parse_ok": self.parse_ok,
            "parse_fail": self.parse_fail,
            "fallbacks": self.fallbacks,
            "last_source": self.last_source,
            "decision": self._decision[0] if self._decision else None,
        }


RECOVERY_INTENTS = ("formation_break", "hold", "suspect_peer")

# Frozen with the mixed-world manifest. A failed development gate does not
# change this text, the model, or the temperature.
RECOVERY_PROMPT = (
    "You are the reasoning agent of one UAV. A local failure transition just "
    "occurred. Your flight computer owns bearing, speed, the released link, "
    "and how long the episode lasts. Do NOT compute or output geometry.\n"
    "Reply with ONE JSON object and nothing else:\n"
    '  {"i": "<intent>", "r": <authority>}\n'
    f"  i  one of {'|'.join(RECOVERY_INTENTS)}\n"
    "  r  the authority you request: 1 = advisory, 3 = override.\n"
    "formation_break asks to release the weakest held link and keep a goal bearing.\n"
    "hold keeps the current command.\n"
    "suspect_peer asks to drop a report the radio residual already rejected.\n"
    "The gate will lower r when the local evidence does not support it."
)


class FailureSelectiveReasoner:
    """One frozen 3B call on a failure transition. Geometry stays local."""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.calls = 0
        self.parse_ok = 0
        self.parse_fail = 0

    def parse(self, text: str) -> tuple[str | None, int | None]:
        match = re.search(r"\{.*\}", text or "", re.S)
        if not match:
            return None, None
        try:
            payload = json.loads(match.group(0))
            intent = str(payload["i"]).strip()
            if intent not in RECOVERY_INTENTS:
                return None, None
            requested = int(payload.get("r", 1))
            return intent, (3 if requested >= 3 else 1)
        except (KeyError, TypeError, ValueError):
            return None, None

    def choose(self, client, digest: dict, kind: str) -> tuple[str | None, int, float]:
        """Return ``(intent, requested authority, wall seconds)``.

        Wall seconds are GPU latency. They are not simulated mission time.
        """
        import time

        prompt = (
            f"Transition {kind}. Own link {digest['link']}. "
            f"Goal distance {digest['goal_m']} m. "
            f"Progress over the stall window {digest['progress_m']} m. "
            f"Rejected reports {', '.join(digest['rejected']) or 'none'}. "
            f"History length {digest['steps']} steps."
        )
        started = time.perf_counter()
        self.calls += 1
        try:
            reply = client(RECOVERY_PROMPT, prompt) or ""
        except Exception:
            self.parse_fail += 1
            return None, 1, time.perf_counter() - started
        intent, requested = self.parse(reply)
        if intent is None:
            self.parse_fail += 1
            return None, 1, time.perf_counter() - started
        self.parse_ok += 1
        return intent, int(requested), time.perf_counter() - started


def ollama_client(host: str, model: str, timeout: float = 8.0):
    """A minimal callable ``(system, user) -> text`` backed by Ollama.

    Returns ``None`` when Ollama is unreachable, so the caller installs no client and every
    vehicle runs the deterministic doctrine instead of stalling the round.
    """
    try:
        import ollama
    except ImportError:
        return None

    client = ollama.Client(host=host, timeout=timeout)

    def call(system: str, user: str) -> str:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options={"temperature": 0.0, "num_predict": 64},
        )
        return (response or {}).get("message", {}).get("content", "")

    return call
