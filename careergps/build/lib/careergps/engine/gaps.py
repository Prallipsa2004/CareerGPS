"""Uncertainty-aware gap analysis (UC1).

Headline match (deterministic, so a perfect profile scores exactly 1.0):

    match = 1 - sum_f  w_f * max(0, r_f - s_f)  /  sum_f r_f * w_f

Uncertainty on top of that:
  * P(gap is real)  = Phi((r - s) / sqrt(sigma_r^2 + sigma_s^2))
  * expected shortfall (closed form) is the ranking key for gaps
  * 5th..95th percentile of match from seeded Monte Carlo draws of requirement AND person
"""
from __future__ import annotations

import numpy as np

from careergps.constants import KINDS
from careergps.engine.profile import Profile
from careergps.engine.uncertainty import (
    combine_sigma,
    expected_shortfall,
    label_gap,
    prob_gap_real,
)
from careergps.store import Store

MC_DRAWS = 500
MAX_GAPS = 40


def match_all(store: Store, s: np.ndarray) -> np.ndarray:
    """Point-estimate match of a level vector against every job. Returns (J,)."""
    denom = (store.R * store.W).sum(axis=1)
    short = (store.W * np.maximum(0.0, store.R - s[None, :])).sum(axis=1)
    return np.where(denom > 0, 1.0 - short / np.maximum(denom, 1e-9), 0.0)


def match_one(store: Store, s: np.ndarray, j: int) -> float:
    r, w = store.R[j], store.W[j]
    denom = float((r * w).sum())
    if denom <= 0:
        return 0.0
    return float(1.0 - (w * np.maximum(0.0, r - s)).sum() / denom)


def _interval(store: Store, p: Profile, j: int, draws: int, seed: int) -> tuple[float, float]:
    r, w, se = store.R[j], store.W[j], store.SE[j]
    act = np.where((r * w) > 0)[0]
    denom = float((r[act] * w[act]).sum())
    if len(act) == 0 or denom <= 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    R = np.clip(rng.normal(r[act], se[act], size=(draws, len(act))), 0, 1)
    S = np.clip(rng.normal(p.level[act], p.sigma[act], size=(draws, len(act))), 0, 1)
    m = 1.0 - (w[act] * np.maximum(0.0, R - S)).sum(axis=1) / denom
    lo, hi = np.percentile(m, [5, 95])
    return float(lo), float(hi)


def analyze(store: Store, p: Profile, j: int, draws: int = MC_DRAWS, seed: int = 0) -> dict:
    r, w, se = store.R[j], store.W[j], store.SE[j]
    s = p.level
    sigma = combine_sigma(se, p.sigma)
    exp_short = expected_shortfall(r, s, sigma) * w
    pgap = prob_gap_real(r, s, sigma)
    point_gap = w * np.maximum(0.0, r - s)

    active = (r * w) > 0
    match = match_one(store, s, j)
    lo, hi = _interval(store, p, j, draws, seed)

    # share of the requirement mass that rests on features the person actually assessed
    mass = r * w
    assessed = p.assessed_mask()
    assessed_share = float(mass[assessed].sum() / mass.sum()) if mass.sum() > 0 else 0.0

    by_kind: dict[str, dict] = {}
    for kind, meta in KINDS.items():
        cols = np.array([k == kind for k in store.feat_kind]) & active
        d = float(mass[cols].sum())
        if d > 0:
            by_kind[kind] = {
                "label": meta["label"],
                "match": float(1.0 - point_gap[cols].sum() / d),
                "features": int(cols.sum()),
            }

    order = np.argsort(-exp_short)
    gaps, fit_factors = [], []
    for i in order:
        if not active[i] or r[i] <= s[i]:
            continue
        row = {
            "key": store.feat_keys[i],
            "name": store.feat_name[i],
            "kind": store.feat_kind[i],
            "group": store.feat_group[i],
            "required": float(r[i]),
            "you": float(s[i]),
            "source": p.source[i],
            "importance": float(w[i]),
            "gap": float(point_gap[i]),
            "expected_gap": float(exp_short[i]),
            "p_gap": float(pgap[i]),
            "label": label_gap(float(pgap[i]), p.source[i]),
            "trainable": bool(store.trainable[i]),
        }
        (gaps if store.trainable[i] else fit_factors).append(row)
        if len(gaps) >= MAX_GAPS and len(fit_factors) >= 10:
            break

    strengths = []
    for i in np.argsort(-mass):
        if active[i] and s[i] >= r[i] and p.source[i] != "unassessed":
            strengths.append({"key": store.feat_keys[i], "name": store.feat_name[i], "kind": store.feat_kind[i],
                              "required": float(r[i]), "you": float(s[i])})
        if len(strengths) >= 10:
            break

    return {
        "job": {"code": store.codes[j], "title": store.titles[j], "description": store.descriptions[j]},
        "match": match,
        "match_low": min(lo, match),
        "match_high": max(hi, match),
        "assessed_share": assessed_share,
        "by_kind": by_kind,
        "gaps": gaps[:MAX_GAPS],
        "fit_factors": fit_factors[:10],
        "strengths": strengths,
        "counts": {
            "confirmed": sum(g["label"] == "confirmed" for g in gaps),
            "likely": sum(g["label"] == "likely" for g in gaps),
            "uncertain": sum(g["label"] == "uncertain" for g in gaps),
            "unassessed": sum(g["label"] == "unassessed" for g in gaps),
        },
    }
