"""Failure-selective recovery episodes.

A vehicle calls a model only when its own bounded history crosses a failure
transition. The model may name a recovery intent. The episode's geometry,
released link, rejoin, and timeout stay deterministic.
"""

from __future__ import annotations

PT = 0.94
HISTORY_STEPS = 100
STALL_WINDOW = 50
STALL_METRES = 2.0
LINK_WINDOW = 20
BALLOT_STEPS = 20
REJOIN_STEPS = 40
ABORT_STEPS = 100
DEADLINE_STEPS = 20  # 10 simulated seconds at dt = 0.5 s
QUORUM = 3  # 2F+1 with F = 1
RETAINED_NEIGHBOURS = 2  # F+1
CHOICES = ("formation_break", "hold", "suspect_peer")


class LocalHistory:
    """At most 100 steps of receiver-computed evidence. No plant truth."""

    def __init__(self) -> None:
        self.goal_m: list[float] = []
        self.link: list[float] = []
        self.rejected: list[tuple[str, ...]] = []

    def observe(self, goal_m: float, linkq: float, rejected: set[str]) -> None:
        self.goal_m.append(float(goal_m))
        self.link.append(float(linkq))
        self.rejected.append(tuple(sorted(rejected)))
        if len(self.goal_m) > HISTORY_STEPS:
            self.goal_m = self.goal_m[-HISTORY_STEPS:]
            self.link = self.link[-HISTORY_STEPS:]
            self.rejected = self.rejected[-HISTORY_STEPS:]

    def local_evidence(self) -> dict:
        """Receiver-computed flags. These are not attack labels."""
        return {
            "stall": self._stalled(),
            "link": self._link_down(),
            "residual": bool(self.rejected and self.rejected[-1]),
        }

    def failure(self) -> str | None:
        """The rising edge of one failure kind.

        Each kind is announced once per episode of that kind. A later stall
        still counts while a rejected report remains, and it is not announced
        until the caller asks again. Call this only when the episode is idle,
        or a suppressed edge is consumed without a model call.
        """
        flags = self.local_evidence()
        announced = {name for name in getattr(self, "_announced", set()) if flags[name]}
        for name in ("residual", "stall", "link"):
            if flags[name] and name not in announced:
                announced.add(name)
                self._announced = announced
                return name
        self._announced = announced
        return None

    def digest(self) -> dict:
        link = self.link[-1] if self.link else 1.0
        goal = self.goal_m[-1] if self.goal_m else 0.0
        earlier = (
            self.goal_m[-STALL_WINDOW] if len(self.goal_m) >= STALL_WINDOW else goal
        )
        return {
            "link": round(link, 3),
            "goal_m": round(goal, 2),
            "progress_m": round(earlier - goal, 2),
            "rejected": list(self.rejected[-1]) if self.rejected else [],
            "steps": len(self.goal_m),
        }

    def _stalled(self) -> bool:
        if len(self.goal_m) < STALL_WINDOW:
            return False
        return self.goal_m[-STALL_WINDOW] - self.goal_m[-1] < STALL_METRES

    def _link_down(self) -> bool:
        if len(self.link) < LINK_WINDOW:
            return False
        return all(value < PT for value in self.link[-LINK_WINDOW:])


class RecoveryEpisode:
    """One admitted recovery intent, ended by the watchdog rather than the model."""

    def __init__(self) -> None:
        self.phase = "idle"
        self.kind: str | None = None
        self.intent = "hold"
        self.requested_at = -(10**9)
        self.started_at: int | None = None
        self.good_steps = 0
        self.calls = 0
        self.deadline_misses = 0
        self.requested_auth = 1

    def trigger(self, step: int, kind: str, reply: str | None = None) -> bool:
        """Return True when this transition should call the model.

        A reply passed here is the deletion arm: it is already known, so the
        episode starts on this step. A live model leaves ``reply`` empty and
        becomes eligible one deadline later.
        """
        if self.phase != "idle":
            return False
        self.kind = kind
        self.requested_at = step
        self.calls += 1
        self.requested_auth = 3
        if reply in CHOICES:
            self.phase = "active"
            self.intent = reply
            self.started_at = step
            self.good_steps = 0
            return True
        self.phase = "waiting"
        self.intent = "hold"
        return True

    def tick(
        self,
        step: int,
        *,
        reply: str | None,
        progress_m: float,
        links_restored: bool,
        requested: int = 1,
    ) -> str:
        """Return the intent in force after this step."""
        if self.phase == "waiting" and step >= self.requested_at + DEADLINE_STEPS:
            if reply in CHOICES:
                self.intent = reply
                self.requested_auth = requested
            else:
                self.intent = "hold"
                self.requested_auth = 1
                self.deadline_misses += 1
            self.phase = "active"
            self.started_at = step
            self.good_steps = 0
        if self.phase != "active":
            return "hold"
        if progress_m > 0.0 and links_restored:
            self.good_steps += 1
        else:
            self.good_steps = 0
        age = step - int(self.started_at)
        if self.good_steps >= REJOIN_STEPS or age >= ABORT_STEPS:
            self.phase = "idle"
            self.intent = "hold"
            self.kind = None
            return "hold"
        return self.intent


def mirror_intent(kind: str) -> str:
    """The deletion arm: same triggers, no model."""
    if kind == "residual":
        return "suspect_peer"
    return "formation_break"


def evidence_authority(
    intent: str,
    *,
    independent_votes: int,
    local_failure: bool,
    residual_ok: bool,
) -> int:
    """Cap requested authority by receiver-computed evidence."""
    if intent == "suspect_peer" and residual_ok:
        return 2
    if intent == "formation_break" and local_failure and independent_votes >= QUORUM:
        return 3
    return 1


def releasable_neighbour(qualities: dict[str, float]) -> str | None:
    """The weakest held link, if at least F+1 reliable neighbours would remain."""
    if len(qualities) <= RETAINED_NEIGHBOURS:
        return None
    reliable = [aid for aid, quality in qualities.items() if quality >= PT]
    if len(reliable) - 1 < RETAINED_NEIGHBOURS:
        return None
    return min(qualities, key=lambda aid: (qualities[aid], aid))
