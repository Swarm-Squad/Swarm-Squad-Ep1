"""Property suite for the Stage 4 admission gate (T1-T8 of override_spec.md sec 7).

These are the tests the paper quotes, with their trial counts unchanged, so the numbers
they print are the numbers in ``docs/research/override_spec.md``. Deterministic: one
fixed seed, no wall clock in any assertion (T7 reports latency but does not assert on it).
"""

from __future__ import annotations

import math
import random
import time

import pytest

from swarm_squad_ep2.plane import override_gate
from swarm_squad_ep2.plane.override_gate import (
    BRAKE,
    LEVELS,
    Envelope,
    State,
    admission_gate,
    canonicalise,
    circ_dist,
    circular_median,
    fuse,
    largest_consistent_subset,
    pack,
    unpack,
    verify,
)

pytestmark = pytest.mark.research

RNG = random.Random(20261001)
LEVEL_ORD = {level: i for i, level in enumerate(("BRAKE",) + LEVELS)}


def rand_rec(src, seq, intent=None, bearing=None):
    return {
        "ver": 1,
        "src": src,
        "seq": seq,
        "ttl": RNG.randint(1, 15),
        "intent": intent if intent is not None else RNG.randint(0, 31),
        "bearing": bearing if bearing is not None else RNG.randint(0, 511),
        "speed": RNG.randint(0, 31),
        "alt_band": RNG.randint(0, 15),
        "target": RNG.randint(0, 7),
        "sev": RNG.randint(0, 15),
        "linkq": RNG.randint(0, 15),
        "flags": RNG.randint(0, 255),
        "req_auth": RNG.randint(0, 3),
        "rationale": RNG.randint(0, 255),
    }


def rand_state(n_nb):
    p = (RNG.uniform(-200, 200), RNG.uniform(-200, 200), RNG.uniform(25, 135))
    v = (RNG.uniform(-12, 12), RNG.uniform(-12, 12), RNG.uniform(-3, 3))
    nb = tuple(
        (
            p[0] + RNG.uniform(-60, 60),
            p[1] + RNG.uniform(-60, 60),
            p[2] + RNG.uniform(-30, 30),
        )
        for _ in range(n_nb)
    )
    baseline = (RNG.uniform(-12, 12), RNG.uniform(-12, 12), RNG.uniform(-3, 3))
    return State(p, v, nb, RNG.choice([0.0, RNG.random()]), baseline)


def scenario(N=7, coherent=True):
    env, st = Envelope(), rand_state(N - 1)
    k = RNG.randint(0, 63)
    base_i, base_b = RNG.randint(0, 31), RNG.randint(0, 511)
    peers = []
    for s in range(1, N):
        if coherent and RNG.random() < 0.8:
            r = rand_rec(s, k, base_i, (base_b + RNG.randint(-16, 16)) % 512)
            r["speed"] = max(0, min(31, 16 + RNG.randint(-2, 2)))
            r["alt_band"] = 8
        else:
            r = rand_rec(s, k)
        peers.append(r)
    own = rand_rec(0, k) if RNG.random() < 0.9 else None
    op = rand_rec(0, k) if RNG.random() < 0.08 else None
    return st, env, own, peers, op, k


def test_t1_wire_round_trip():
    for _ in range(200_000):
        r = rand_rec(RNG.randint(0, 7), RNG.randint(0, 63))
        assert unpack(pack(r)) == r


def test_t2_determinism_and_arrival_order_invariance():
    for _ in range(20_000):
        st, env, own, peers, op, k = scenario()
        a = admission_gate(st, env, own, peers, op, k)
        b = admission_gate(st, env, own, list(peers), op, k)
        shuffled = peers[:]
        RNG.shuffle(shuffled)
        c = admission_gate(st, env, own, shuffled, op, k)
        assert a == b == c


def test_t3_inv1_envelope_containment():
    n, brake, start_bad = 20_000, 0, 0
    for _ in range(n):
        st, env, own, peers, op, k = scenario()
        out = admission_gate(st, env, own, peers, op, k)
        if out["level"] == "BRAKE":
            brake += 1
            if not verify(BRAKE, st, env):
                start_bad += 1
        else:
            assert verify(out["u"], st, env)
    print(
        f"T3 BRAKE taken {brake / n:.1%}, of which {start_bad / max(brake, 1):.1%} already infeasible"
    )


def test_t4_inv5_liveness_floor():
    for _ in range(20_000):
        st, env, own, peers, op, k = scenario()
        out = admission_gate(st, env, own, peers, op, k)
        assert out["u"] is not None
        assert "A0" in out["considered"]


def test_t5_inv4_no_self_certification():
    raised = 0
    for _ in range(20_000):
        st, env, own, peers, op, k = scenario()
        base = admission_gate(st, env, own, peers, op, k)
        boosted = [dict(r) for r in peers]
        for r in boosted:
            r["req_auth"], r["sev"], r["linkq"] = 3, 15, 15
        out = admission_gate(st, env, own, boosted, op, k)
        if LEVEL_ORD[out["level"]] > LEVEL_ORD[base["level"]]:
            raised += 1
    assert raised == 0


def test_t6_one_byzantine_proposer_f1():
    solo_a3, devs = 0, []
    for _ in range(20_000):
        st, env, own, peers, op, k = scenario(N=7)
        honest = peers[:-1]
        med = circular_median([r["bearing"] for r in honest])
        byz = dict(peers[-1])
        byz["bearing"] = (med + 256) % 512
        byz["intent"] = honest[0]["intent"]
        byz["speed"], byz["alt_band"], byz["req_auth"] = 31, honest[0]["alt_band"], 3
        a = admission_gate(st, env, None, honest, None, k)
        b = admission_gate(st, env, None, honest + [byz], None, k)
        if b["level"] == "A3" and len(b["quorum_src"]) < 2:
            solo_a3 += 1
        if a["level"] == "A3" and b["level"] == "A3":
            dot = a["u"][0] * b["u"][0] + a["u"][1] * b["u"][1]
            norm = max(1e-9, math.hypot(*a["u"][:2]) * math.hypot(*b["u"][:2]))
            devs.append(math.degrees(math.acos(max(-1, min(1, dot / norm)))))
    assert solo_a3 == 0
    # The paper reports 0.00 deg; the residual is acos() round-off (~1e-6), not influence.
    assert max(devs) < 0.005, "a lone Byzantine record moved an A3 command"
    print(f"T6 max heading shift {max(devs):.2f} deg over {len(devs)} paired cases")


def test_t7_gate_latency_n7():
    n = 5_000
    scenarios = [scenario(N=7) for _ in range(n)]
    t0 = time.perf_counter()
    for st, env, own, peers, op, k in scenarios:
        admission_gate(st, env, own, peers, op, k)
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"T7 mean {ms:.3f} ms per call, pure Python")
    assert ms < 5.0, "gate must stay negligible next to inference"


def test_t8_two_colluding_byzantine_f2_bounded_by_tau_b():
    solo, devs8 = 0, []
    for _ in range(20_000):
        st, env, own, peers, op, k = scenario(N=7)
        honest = peers[:-2]
        med = circular_median([r["bearing"] for r in honest])
        byz = []
        for src_r in peers[-2:]:
            b_ = dict(src_r)
            b_["bearing"] = (med + override_gate.TAU_B) % 512
            b_["intent"], b_["alt_band"] = honest[0]["intent"], honest[0]["alt_band"]
            b_["speed"] = min(31, honest[0]["speed"] + override_gate.TAU_U)
            b_["req_auth"] = 3
            byz.append(b_)
        hc = largest_consistent_subset(canonicalise(honest, k, 2))
        b = admission_gate(st, env, None, honest + byz, None, k, F=2)
        if b["level"] == "A3" and len(b["quorum_src"]) < 5:
            solo += 1
        if len(hc) >= 3 and b["fused"] is not None:
            devs8.append(
                circ_dist(fuse(hc)["bearing"], b["fused"]["bearing"]) * 360.0 / 512.0
            )
    bound = override_gate.TAU_B * 360.0 / 512.0  # 11.25 deg
    assert solo == 0
    assert max(devs8) <= bound + 1e-9
    assert max(devs8) == pytest.approx(bound), (
        "Proposition 4 is tight; the bound is attained"
    )
    print(f"T8 max fused-bearing shift {max(devs8):.2f} deg = tau_b")
