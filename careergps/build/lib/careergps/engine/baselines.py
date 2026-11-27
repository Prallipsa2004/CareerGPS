"""Evaluation helpers: baseline strategy and scoring that match what the ROI planner optimises.

The planner minimises *expected* shortfall under uncertainty, so the fair comparison score is the expected
match; we also report the plain point-estimate match. Both are 1 - weighted shortfall / total requirement.
"""
from __future__ import annotations

import numpy as np

from careergps.engine.profile import Profile
from careergps.engine.roi import LEARNED_SIGMA
from careergps.engine.uncertainty import combine_sigma, expected_shortfall
from careergps.store import Store


def expected_match(store: Store, level: np.ndarray, sigma: np.ndarray, j: int) -> float:
    r, w = store.R[j], store.W[j]
    denom = float((r * w).sum())
    if denom <= 0:
        return 0.0
    short = expected_shortfall(r, level, combine_sigma(store.SE[j], sigma)) * w
    return float(1.0 - short.sum() / denom)


def naive_levels(store: Store, p: Profile, j: int, budget: float) -> tuple[np.ndarray, np.ndarray]:
    """Largest-gap-first baseline: repeatedly close the biggest remaining trainable gap w*(r-s), ignoring
    cost and nearby jobs, spending exactly `budget` effort points (the last pick is partial)."""
    r, w = store.R[j], store.W[j]
    s, sig, spent = p.level.copy(), p.sigma.copy(), 0.0
    while True:
        raw = np.where(store.trainable, w * np.maximum(0.0, r - s), 0.0)
        f = int(np.argmax(raw))
        if raw[f] <= 1e-9:
            break
        cost = float(store.unit_cost[f] * (r[f] - s[f]))
        if spent + cost > budget:
            s[f] += (r[f] - s[f]) * max(0.0, (budget - spent) / cost)
            sig[f] = min(sig[f], LEARNED_SIGMA)
            break
        s[f] = r[f]
        sig[f] = min(sig[f], LEARNED_SIGMA)
        spent += cost
    return s, sig


def plan_levels(store: Store, p: Profile, plan: dict, budget: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Replay a plan's steps up to `budget`; returns final levels, sigmas and the effort actually spent."""
    s, sig, spent = p.level.copy(), p.sigma.copy(), 0.0
    for st in plan["steps"]:
        if st["cumulative_effort"] > budget + 1e-9:
            break
        i = store.feat_idx[st["key"]]
        s[i], sig[i] = st["to_level"], min(sig[i], LEARNED_SIGMA)
        spent = st["cumulative_effort"]
    return s, sig, spent
