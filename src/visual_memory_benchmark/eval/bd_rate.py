"""Bjontegaard Delta Rate (BD-Rate) and BD-Quality evaluation metrics.

Uses monotone piecewise cubic Hermite interpolation (PCHIP) over log-rate vs.
quality on the strictly overlapping interval between anchor and test curves.
Negative BD-Rate percentages indicate byte savings at equal quality.
"""
from __future__ import annotations

import math
import random
from typing import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator


def _clean_curve(rates: Sequence[float], qualities: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    if len(rates) != len(qualities) or len(rates) < 2:
        raise ValueError("rates and qualities must have the same length >= 2")
    r = np.asarray(rates, dtype=np.float64)
    q = np.asarray(qualities, dtype=np.float64)
    mask = np.isfinite(r) & np.isfinite(q) & (r > 0.0)
    r = r[mask]
    q = q[mask]
    if r.size < 2:
        raise ValueError("Need at least 2 finite positive-rate points")
    # Sort by rate and average duplicates in rate.
    uniq_r = np.unique(r)
    avg_q = np.array([q[r == rv].mean() for rv in uniq_r], dtype=np.float64)
    return uniq_r, avg_q


def _pchip_integral(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float:
    interp = PchipInterpolator(x, y, extrapolate=False)
    anti = interp.antiderivative()
    return float(anti(hi) - anti(lo))


def _ensure_strictly_increasing_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Group duplicate x-values by keeping the minimum y (lowest log-rate Pareto point)."""
    if x.size < 2:
        return None
    uniq_x = np.unique(x)
    if uniq_x.size < 2:
        return None
    min_y = np.array([y[x == xv].min() for xv in uniq_x], dtype=np.float64)
    return uniq_x, min_y


def bd_quality(
    anchor_rates: Sequence[float],
    anchor_qualities: Sequence[float],
    test_rates: Sequence[float],
    test_qualities: Sequence[float],
) -> dict[str, float | bool | None]:
    """Compute average quality delta (test - anchor) over overlapping log-rate range."""
    r1, q1 = _clean_curve(anchor_rates, anchor_qualities)
    r2, q2 = _clean_curve(test_rates, test_qualities)
    lr1, lr2 = np.log(r1), np.log(r2)
    lo = max(float(lr1.min()), float(lr2.min()))
    hi = min(float(lr1.max()), float(lr2.max()))
    if hi <= lo:
        return {
            "bd_quality": None,
            "overlap_min_rate": math.exp(lo),
            "overlap_max_rate": math.exp(hi),
            "valid": False,
        }
    avg1 = _pchip_integral(lr1, q1, lo, hi) / (hi - lo)
    avg2 = _pchip_integral(lr2, q2, lo, hi) / (hi - lo)
    return {
        "bd_quality": float(avg2 - avg1),
        "overlap_min_rate": float(math.exp(lo)),
        "overlap_max_rate": float(math.exp(hi)),
        "valid": True,
    }


def bd_rate(
    anchor_rates: Sequence[float],
    anchor_qualities: Sequence[float],
    test_rates: Sequence[float],
    test_qualities: Sequence[float],
    *,
    allow_monotone_envelope: bool = True,
) -> dict[str, float | bool | str | None]:
    """Compute BD-Rate (%) of ``test`` relative to ``anchor``.

    Returns negative ``bd_rate_pct`` when ``test`` uses fewer bytes than ``anchor``
    to reach the same quality (e.g. -50.0 means 2x smaller at equal quality).
    """
    r1, q1 = _clean_curve(anchor_rates, anchor_qualities)
    r2, q2 = _clean_curve(test_rates, test_qualities)
    lr1, lr2 = np.log(r1), np.log(r2)

    q1_use, lr1_use = q1.copy(), lr1.copy()
    q2_use, lr2_use = q2.copy(), lr2.copy()

    def _is_strictly_increasing(arr: np.ndarray) -> bool:
        return bool(arr.size >= 2 and np.all(np.diff(arr) > 0.0))

    note = "exact"
    if not _is_strictly_increasing(q1_use) or not _is_strictly_increasing(q2_use):
        if not allow_monotone_envelope:
            return {
                "bd_rate_pct": None,
                "overlap_min": None,
                "overlap_max": None,
                "valid": False,
                "note": "non_monotonic_quality",
            }
        # Use isotonic cumulative maximum envelope to keep the upper Pareto frontier.
        q1_use = np.maximum.accumulate(q1_use)
        q2_use = np.maximum.accumulate(q2_use)
        # Keep the earliest (lowest-rate) point achieving each unique quality plateau.
        pair1 = _ensure_strictly_increasing_xy(q1_use, lr1_use)
        pair2 = _ensure_strictly_increasing_xy(q2_use, lr2_use)
        if pair1 is None or pair2 is None:
            return {
                "bd_rate_pct": None,
                "overlap_min": None,
                "overlap_max": None,
                "valid": False,
                "note": "degenerate_quality_curve",
            }
        q1_use, lr1_use = pair1
        q2_use, lr2_use = pair2
        note = "monotone_envelope"

    lo = max(float(q1_use.min()), float(q2_use.min()))
    hi = min(float(q1_use.max()), float(q2_use.max()))
    if hi <= lo:
        return {
            "bd_rate_pct": None,
            "overlap_min": float(lo),
            "overlap_max": float(hi),
            "valid": False,
            "note": "no_quality_overlap",
        }

    avg_lr1 = _pchip_integral(q1_use, lr1_use, lo, hi) / (hi - lo)
    avg_lr2 = _pchip_integral(q2_use, lr2_use, lo, hi) / (hi - lo)
    pct = (math.exp(avg_lr2 - avg_lr1) - 1.0) * 100.0
    return {
        "bd_rate_pct": float(pct),
        "overlap_min": float(lo),
        "overlap_max": float(hi),
        "valid": True,
        "note": note,
    }


def paired_bootstrap_bd_rate(
    anchor_rates_per_sample: np.ndarray,
    anchor_qualities_per_sample: np.ndarray,
    test_rates_per_sample: np.ndarray,
    test_qualities_per_sample: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 20260820,
) -> dict[str, float | int | bool | None]:
    """Paired image-clustered bootstrap 95% CI for BD-Rate and BD-Quality.

    All four input arrays must have shape ``(N_images, N_budgets)``.
    """
    ar = np.asarray(anchor_rates_per_sample, dtype=np.float64)
    aq = np.asarray(anchor_qualities_per_sample, dtype=np.float64)
    tr = np.asarray(test_rates_per_sample, dtype=np.float64)
    tq = np.asarray(test_qualities_per_sample, dtype=np.float64)
    if not (ar.shape == aq.shape == tr.shape == tq.shape) or ar.ndim != 2:
        raise ValueError("All inputs must share shape (N_images, N_budgets)")

    n_images = ar.shape[0]
    point_r = bd_rate(ar.mean(axis=0), aq.mean(axis=0), tr.mean(axis=0), tq.mean(axis=0))
    point_q = bd_quality(ar.mean(axis=0), aq.mean(axis=0), tr.mean(axis=0), tq.mean(axis=0))

    rng = np.random.default_rng(seed)
    br_draws: list[float] = []
    bq_draws: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n_images, size=n_images)
        res_r = bd_rate(ar[idx].mean(axis=0), aq[idx].mean(axis=0), tr[idx].mean(axis=0), tq[idx].mean(axis=0))
        if res_r["valid"] and res_r["bd_rate_pct"] is not None:
            br_draws.append(float(res_r["bd_rate_pct"]))
        res_q = bd_quality(ar[idx].mean(axis=0), aq[idx].mean(axis=0), tr[idx].mean(axis=0), tq[idx].mean(axis=0))
        if res_q["valid"] and res_q["bd_quality"] is not None:
            bq_draws.append(float(res_q["bd_quality"]))

    br_draws.sort()
    bq_draws.sort()

    def _ci(draws: list[float]) -> tuple[float | None, float | None]:
        if len(draws) < 20:
            return None, None
        return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    br_lo, br_hi = _ci(br_draws)
    bq_lo, bq_hi = _ci(bq_draws)
    return {
        "bd_rate_pct": point_r["bd_rate_pct"],
        "bd_rate_ci95_low": br_lo,
        "bd_rate_ci95_high": br_hi,
        "bd_rate_valid_draws": len(br_draws),
        "bd_quality": point_q["bd_quality"],
        "bd_quality_ci95_low": bq_lo,
        "bd_quality_ci95_high": bq_hi,
        "bd_quality_valid_draws": len(bq_draws),
        "n_images": n_images,
        "n_resamples": n_resamples,
        "valid": bool(point_r["valid"]),
    }
