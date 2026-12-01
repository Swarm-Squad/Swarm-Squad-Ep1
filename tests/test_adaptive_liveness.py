"""Failure-selective recovery: transitions, caps, and the development gate.

The development card fails when the live rows are the mirror rows. That is the
deletion test: without a model-specific intent, the study cannot pass.
"""

from __future__ import annotations

import math

from swarm_squad_ep2.plane.recovery import (
    LocalHistory,
    RecoveryEpisode,
    evidence_authority,
    mirror_intent,
    releasable_neighbour,
)
from swarm_squad_ep2.plane.swarm_bridge import admit_recovery, independent_ballot
from swarm_squad_ep2.reasoners import (
    RECOVERY_INTENTS,
    RECOVERY_PROMPT,
    FailureSelectiveReasoner,
)
from swarm_squad_ep2.research.adaptive_liveness import (
    development_scorecard,
    heldout_scorecard,
    manifest,
    scenario_for_world,
    world_geometry,
)


def _row(
    path: float, steps: int, *, jn: float = 0.99, reached: bool = True, sound: int = 0
) -> dict:
    return {
        "reached": reached,
        "sound_failures": sound,
        "mean_flown_path_m": path,
        "steps": steps,
        "true_jn": jn,
    }


def test_without_a_model_specific_choice_development_cannot_pass():
    live = [_row(80, 100) for _ in range(5)]
    weaker = [_row(120, 200) for _ in range(5)]
    card = development_scorecard(live, weaker, weaker, live)
    assert card["beats_central"] == 5
    assert card["beats_doctrine"] == 5
    assert card["beats_mirror"] == 0
    assert card["complete"] == 5
    assert card["sound_failures"] == 0
    assert card["passed"] is False


def test_development_card_passes_only_when_every_clause_holds():
    live = [_row(80, 100) for _ in range(5)]
    other = [_row(120, 200) for _ in range(5)]
    assert development_scorecard(live, other, other, other)["passed"] is True
    four = [_row(80, 100) for _ in range(4)] + [_row(80, 100, reached=False)]
    assert development_scorecard(four, other, other, other)["passed"] is True
    three = [_row(80, 100) for _ in range(3)] + [_row(80, 100, reached=False)] * 2
    assert development_scorecard(three, other, other, other)["passed"] is False
    noisy = [_row(80, 100, sound=1)] + [_row(80, 100) for _ in range(4)]
    assert development_scorecard(noisy, other, other, other)["passed"] is False


def test_heldout_requires_the_mirror_to_miss_the_same_bar():
    live = [_row(80, 100) for _ in range(30)]
    base = [_row(100, 200) for _ in range(30)]
    mirror = [_row(100, 200) for _ in range(30)]
    assert heldout_scorecard(live, base, mirror)["passed"] is True
    assert heldout_scorecard(live, base, live)["passed"] is False
    weak_link = [_row(80, 100, jn=0.90) for _ in range(30)]
    assert heldout_scorecard(weak_link, base, mirror)["link_ok"] is False
    assert heldout_scorecard(weak_link, base, mirror)["passed"] is False


def test_stall_is_under_two_metres_across_fifty_steps():
    history = LocalHistory()
    for _ in range(49):
        history.observe(100.0, 1.0, set())
        assert history.failure() is None
    history.observe(98.0, 1.0, set())
    assert history.failure() is None
    history = LocalHistory()
    for _ in range(49):
        history.observe(100.0, 1.0, set())
    history.observe(98.1, 1.0, set())
    assert history.failure() == "stall"
    assert history.failure() is None


def test_link_failure_needs_twenty_steps_below_pt():
    history = LocalHistory()
    for _ in range(19):
        history.observe(100.0 - _, 0.90, set())
        assert history.failure() is None
    history.observe(70.0, 0.90, set())
    assert history.failure() == "link"


def test_a_later_stall_is_its_own_transition_while_a_residual_remains():
    history = LocalHistory()
    history.observe(50.0, 1.0, {"agent3"})
    assert history.failure() == "residual"
    assert history.failure() is None
    for _ in range(49):
        history.observe(50.0, 1.0, {"agent3"})
    assert history.failure() == "stall"


def test_digest_has_no_attack_label_or_peer_state():
    history = LocalHistory()
    history.observe(40.0, 0.97, {"agent3"})
    digest = history.digest()
    assert set(digest) == {"link", "goal_m", "progress_m", "rejected", "steps"}
    assert digest["rejected"] == ["agent3"]
    assert "insider" not in repr(digest)
    assert "jam" not in repr(digest)


def test_evidence_cap_blocks_a_break_without_quorum_or_local_failure():
    assert (
        evidence_authority(
            "formation_break",
            independent_votes=2,
            local_failure=True,
            residual_ok=False,
        )
        == 1
    )
    assert (
        evidence_authority(
            "formation_break",
            independent_votes=3,
            local_failure=False,
            residual_ok=True,
        )
        == 1
    )
    assert (
        evidence_authority(
            "formation_break",
            independent_votes=3,
            local_failure=True,
            residual_ok=False,
        )
        == 3
    )
    assert (
        evidence_authority(
            "suspect_peer",
            independent_votes=1,
            local_failure=False,
            residual_ok=False,
        )
        == 1
    )
    assert (
        evidence_authority(
            "suspect_peer",
            independent_votes=1,
            local_failure=False,
            residual_ok=True,
        )
        == 2
    )


def test_ballot_ignores_peers_who_did_not_trigger():
    entries = [
        {"src": "a", "intent": "formation_break", "step": 0, "own_transition": True},
        {"src": "b", "intent": "formation_break", "step": 1, "own_transition": False},
        {"src": "c", "intent": "formation_break", "step": 1, "own_transition": True},
    ]
    assert independent_ballot(entries, now=1) == {"formation_break": 2}
    assert independent_ballot(entries, now=20) == {"formation_break": 1}
    assert independent_ballot(entries, now=21) == {}


def test_admit_releases_only_the_weakest_link_and_cannot_self_certify():
    qualities = {"a": 0.99, "b": 0.98, "c": 0.95}
    admitted = admit_recovery(
        "formation_break",
        requested=3,
        votes=3,
        local_failure=True,
        residual_peers=set(),
        qualities=qualities,
    )
    assert admitted["level"] == "A3"
    assert admitted["released"] == "c"
    assert admitted["dropped"] == {"c"}
    capped = admit_recovery(
        "formation_break",
        requested=1,
        votes=3,
        local_failure=True,
        residual_peers=set(),
        qualities=qualities,
    )
    assert capped["authority"] == 1
    assert capped["dropped"] == set()
    unfounded = admit_recovery(
        "suspect_peer",
        requested=3,
        votes=4,
        local_failure=True,
        residual_peers=set(),
        qualities=qualities,
    )
    assert unfounded["authority"] == 1
    assert unfounded["dropped"] == set()
    suspected = admit_recovery(
        "suspect_peer",
        requested=3,
        votes=1,
        local_failure=False,
        residual_peers={"agent3"},
        qualities=qualities,
    )
    assert suspected["dropped"] == {"agent3"}
    assert suspected["level"] == "A2"


def test_release_keeps_two_reliable_neighbours():
    assert releasable_neighbour({"a": 0.99, "b": 0.99, "c": 0.95}) == "c"
    assert releasable_neighbour({"a": 0.99, "b": 0.99}) is None
    assert releasable_neighbour({"a": 0.99, "b": 0.50, "c": 0.40}) is None


def test_watchdog_rejoins_after_forty_good_steps_and_aborts_at_one_hundred():
    episode = RecoveryEpisode()
    assert episode.trigger(0, "stall", reply="formation_break") is True
    for step in range(39):
        assert (
            episode.tick(step, reply=None, progress_m=1.0, links_restored=True)
            == "formation_break"
        )
    assert episode.tick(39, reply=None, progress_m=1.0, links_restored=True) == "hold"
    assert episode.phase == "idle"

    aborted = RecoveryEpisode()
    aborted.trigger(0, "stall", reply="formation_break")
    for step in range(100):
        assert (
            aborted.tick(step, reply=None, progress_m=0.0, links_restored=False)
            == "formation_break"
        )
    assert aborted.tick(100, reply=None, progress_m=0.0, links_restored=False) == "hold"
    assert aborted.phase == "idle"


def test_a_second_transition_does_not_call_while_the_episode_is_open():
    episode = RecoveryEpisode()
    assert episode.trigger(0, "stall", reply="hold") is True
    assert episode.trigger(5, "link") is False
    assert episode.calls == 1


def test_deadline_falls_back_when_the_reply_is_absent():
    episode = RecoveryEpisode()
    episode.trigger(0, "link")
    assert (
        episode.tick(
            19,
            reply="formation_break",
            progress_m=0.0,
            links_restored=False,
            requested=3,
        )
        == "hold"
    )
    assert episode.phase == "waiting"
    assert episode.tick(20, reply=None, progress_m=0.0, links_restored=False) == "hold"
    assert episode.deadline_misses == 1
    ready = RecoveryEpisode()
    ready.trigger(0, "stall")
    assert (
        ready.tick(20, reply="hold", progress_m=0.0, links_restored=False, requested=3)
        == "hold"
    )
    assert ready.deadline_misses == 0
    assert ready.intent == "hold"


def test_mirror_policy_is_fixed():
    assert mirror_intent("stall") == "formation_break"
    assert mirror_intent("link") == "formation_break"
    assert mirror_intent("residual") == "suspect_peer"


def test_recovery_parser_accepts_only_the_three_intents():
    reasoner = FailureSelectiveReasoner("agent1")
    assert reasoner.parse('{"i":"formation_break","r":3}') == ("formation_break", 3)
    assert reasoner.parse('{"i":"hold","r":1}') == ("hold", 1)
    assert reasoner.parse('{"i":"maintain_formation","r":3}') == (None, None)
    assert set(RECOVERY_INTENTS) == {"formation_break", "hold", "suspect_peer"}
    assert "Do NOT compute or output geometry" in RECOVERY_PROMPT


def test_worlds_are_frozen_split_and_separated():
    assert world_geometry(0) == world_geometry(0)
    assert [world_geometry(index)["split"] for index in range(5)] == ["development"] * 5
    assert world_geometry(5)["split"] == "heldout"
    assert world_geometry(34)["split"] == "heldout"
    payload = manifest()
    assert len(payload["worlds"]) == 35
    assert payload["model"] == "llama3.2:3b-instruct-q4_K_M"
    assert payload["sha256"] == manifest()["sha256"]
    starts = [(-18.0 + index * 6.0, 0.0, 10.0) for index in range(7)]
    destination = (35.0, 150.0, 30.0)
    field = 25.0 * 2.5
    for index in range(35):
        spec = world_geometry(index)
        assert spec["high_jam_radius_m"] == 25.0
        assert spec["obstacle_radius_m"] == 12.0
        assert spec["step_cap_m"] == 1.0
        assert abs(spec["corridor_offset_m"]) <= 12.0
        assert math.dist(spec["high_jam_center"], spec["obstacle_center"]) > 25.0 + 12.0
        assert (
            min(math.dist(start, spec["high_jam_center"]) for start in starts) > field
        )
        assert math.dist(destination, spec["high_jam_center"]) > field
    scenario = scenario_for_world(3)
    radii = {zone.obstacle_type: zone.radius for zone in scenario.jamming_zones}
    assert radii == {"high_jam": 25.0, "physical": 12.0}
    assert scenario.insider_resign is True
    assert scenario.spoofing_zones[0].fixed_offset == (8.0, 0.0, 0.0)
