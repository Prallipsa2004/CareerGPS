"""Pivot mode (UC4): where can I go from here?

Readiness alone is misleading: a very experienced person is "ready" for every easier job. So each job gets
two numbers and the ranking uses their harmonic mean (like an F-score):

    readiness  m = share of the job's requirement you already meet            (recall-like)
    skill use  u = share of your (job-weighted) skills that the job puts to use (precision-like)
    fit        F = 2 m u / (m + u)

Jobs far below your level have low u; jobs far above have low m; the best moves score high on both.
"""
from __future__ import annotations

import numpy as np

from careergps.engine.gaps import match_all
from careergps.engine.profile import Profile
from careergps.store import Store


def skill_use_all(store: Store, s: np.ndarray) -> np.ndarray:
    used = (store.W * np.minimum(s[None, :], store.R)).sum(axis=1)
    avail = (store.W * s[None, :]).sum(axis=1)
    return np.where(avail > 0, used / np.maximum(avail, 1e-9), 0.0)


def fit_score(m: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.where(m + u > 0, 2 * m * u / np.maximum(m + u, 1e-9), 0.0)


def pivot(
    store: Store,
    p: Profile,
    allowed: np.ndarray | None = None,
    current: int | None = None,
    limit: int = 15,
) -> dict:
    allowed = np.ones(store.n_jobs, dtype=bool) if allowed is None else allowed.copy()
    if current is not None:
        allowed[current] = False
    s = p.level
    m = match_all(store, s)
    u = skill_use_all(store, s)
    f = fit_score(m, u)
    short = np.maximum(0.0, store.R - s[None, :]) * store.W
    effort = (short * store.unit_cost[None, :] * store.trainable[None, :]).sum(axis=1)

    idx = np.where(allowed)[0]
    order = idx[np.lexsort((effort[idx], -f[idx]))][:limit]
    mass = store.R * store.W
    rows = []
    for j in order:
        strengths = [
            {"key": store.feat_keys[i], "name": store.feat_name[i], "kind": store.feat_kind[i]}
            for i in np.argsort(-mass[j]) if mass[j, i] > 0 and s[i] >= store.R[j, i]
        ][:3]
        gap_i = np.argsort(-(short[j] * store.trainable))[:3]
        gaps = [
            {"key": store.feat_keys[i], "name": store.feat_name[i], "kind": store.feat_kind[i],
             "required": float(store.R[j, i]), "you": float(s[i])}
            for i in gap_i if short[j, i] > 1e-6
        ]
        fit_i = np.argsort(-(short[j] * ~store.trainable))[:2]
        fit = [
            {"key": store.feat_keys[i], "name": store.feat_name[i], "required": float(store.R[j, i]), "you": float(s[i])}
            for i in fit_i if short[j, i] > 0.02 and not store.trainable[i]
        ]
        rows.append(
            {
                "code": store.codes[j],
                "title": store.titles[j],
                "description": store.descriptions[j],
                "fit": float(f[j]),
                "match": float(m[j]),
                "skill_use": float(u[j]),
                "effort": float(effort[j]),
                "strengths": strengths,
                "top_gaps": gaps,
                "fit_factors": fit,
            }
        )
    return {"from": None if current is None else {"code": store.codes[current], "title": store.titles[current]},
            "allowed_jobs": int(allowed.sum()), "results": rows}
