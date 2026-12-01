"""Receiver-side range residual for a signed position report.

The check inverts received power with the LOS link budget. It never reads a
geometric distance. The tolerance is one standard deviation of the channel's
LOS shadow fading, converted to metres at the estimated range. It is not fit
to an attack magnitude.

A common translation of every reported position leaves pairwise ranges equal
to the radio range, so the residual does not fire. That is the failure mode
in Park and Yoo, arXiv:2608.06885.
"""

from __future__ import annotations

import math

# Frozen from V2VChannelModel.ChannelParams on 21 Oct 2026. A test asserts the
# live channel still has these values. Changing the channel does not silently
# retune the gate.
FROZEN_TX_POWER_DBM = 23.0
FROZEN_PL0_DB = 47.86
FROZEN_D0_M = 1.0
FROZEN_N_LOS = 2.0
FROZEN_SIGMA_LOS_DB = 3.0


def implied_range_m(
    prx_dbm: float,
    *,
    tx_power_dbm: float = FROZEN_TX_POWER_DBM,
    pl0_db: float = FROZEN_PL0_DB,
    d0_m: float = FROZEN_D0_M,
    n_los: float = FROZEN_N_LOS,
) -> float:
    """Invert the deterministic LOS budget. ``prx`` is the only measurement."""
    pl = tx_power_dbm - prx_dbm
    return d0_m * 10.0 ** ((pl - pl0_db) / (10.0 * n_los))


def range_tolerance_m(
    range_hat_m: float,
    *,
    sigma_db: float = FROZEN_SIGMA_LOS_DB,
    n_los: float = FROZEN_N_LOS,
) -> float:
    """Half-width, in metres, of a 1-sigma shadow error at ``range_hat_m``."""
    factor = 10.0 ** (sigma_db / (10.0 * n_los))
    return abs(range_hat_m) * abs(factor - 1.0)


def report_consistent(
    reported_range_m: float,
    prx_dbm: float,
    *,
    sigma_db: float = FROZEN_SIGMA_LOS_DB,
    n_los: float = FROZEN_N_LOS,
    tx_power_dbm: float = FROZEN_TX_POWER_DBM,
    pl0_db: float = FROZEN_PL0_DB,
    d0_m: float = FROZEN_D0_M,
) -> bool:
    """True when the range implied by reported positions agrees with received power."""
    hat = implied_range_m(
        prx_dbm,
        tx_power_dbm=tx_power_dbm,
        pl0_db=pl0_db,
        d0_m=d0_m,
        n_los=n_los,
    )
    return (
        abs(reported_range_m - hat)
        <= range_tolerance_m(hat, sigma_db=sigma_db, n_los=n_los) + 1e-9
    )


def filter_reported_neighbours(
    own_reported: tuple[float, float, float],
    reported: dict[str, tuple[float, float, float]],
    prx_dbm_by_id: dict[str, float],
) -> dict[str, tuple[float, float, float]]:
    """Drop neighbours whose reported range disagrees with their received power.

    ``own_reported`` is this vehicle's reported position, not the plant position.
    A common-mode shift moves both ends and the pairwise range still matches
    the radio. A missing power measurement is kept: the check fails open when
    the radio did not speak.
    """
    kept: dict[str, tuple[float, float, float]] = {}
    for nid, pos in reported.items():
        prx = prx_dbm_by_id.get(nid)
        if prx is None:
            kept[nid] = pos
            continue
        reported_range = math.dist(own_reported, pos)
        if report_consistent(reported_range, prx):
            kept[nid] = pos
    return kept
