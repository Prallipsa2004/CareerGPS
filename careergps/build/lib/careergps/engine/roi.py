"""Skill ROI (UC2): a greedy learning plan ranked by gain per unit of effort.

Portfolio: the target job (weight 1 - b) plus the k other jobs the person is closest to (sharing weight b),
so a skill that helps several nearby jobs scores higher than one that only helps the target.

One step raises one trainable feature by one step (1/7 of the range, or 0.5 for a tool).
    value(f) = sum_j a_j * w_jf * (E_jf(before) - E_jf(after)) / D_j        D_j = sum_f r_jf w_jf
    cost(f)  = unit_cost_f * (level_after - level_before)                    (relative effort points)
    pick argmax value / cost, apply, repeat.   Abilities are never picked (they are fit factors).
"""
from __future__ import annotations

import numpy as np

from careergps.constants import READY_THRESHOLD
from careergps.engine.gaps import match_all, match_one
from careergps.engine.profile import Profile
from careergps.engine.uncertainty import combine_sigma, expected_shortfall
from careergps.store import Store

LEARNED_SIGMA = 0.10     # after you learn something, we trust that level to this degree


def _portfolio(store: Store, p: Profile, target: int, allowed: np.ndarray, k: int, breadth: float):
    if k <= 0 or breadth <= 0:
        return [target], np.array([1.0])
    m = match_all(store, p.level)
    m = np.where(allowed, m, -np.inf)
    m[target] = -np.inf
    order = [int(i) for i in np.argsort(-m)[:k] if np.isfinite(m[i])]
    if not order:
        return [target], np.array([1.0])
    weights = np.array([1.0 - breadth] + [breadth / len(order)] * len(order))
    return [target] + order, weights


def plan(
    store: Store,
    p: Profile,
    target: int,
    allowed: np.ndarray | None = None,
    steps: int = 12,
    breadth: float = 0.35,
    k_neighbors: int = 10,
) -> dict:
    allowed = np.ones(store.n_jobs, dtype=bool) if allowed is None else allowed
    P, a = _portfolio(store, p, target, allowed, k_neighbors, breadth)
    Rp, Wp, SEp = store.R[P], store.W[P], store.SE[P]
    D = np.maximum((Rp * Wp).sum(axis=1), 1e-9)
    active = (Rp * Wp) > 0
    cap = Rp.max(axis=0)

    s = p.level.copy()
    sig = p.sigma.copy()
    s_start = s.copy()

    def exp_short(level, sigma_s):
        return expected_shortfall(Rp, level[None, :], combine_sigma(SEp, sigma_s[None, :])) * active

    out_steps = []
    curve = [{"effort": 0.0, "match": match_one(store, s, target)}]
    cum = 0.0

    for n in range(1, steps + 1):
        eligible = store.trainable & (s < cap - 1e-6)
        if not eligible.any():
            break
        s_next = np.minimum(s + store.step, cap)
        sig_next = np.minimum(sig, LEARNED_SIGMA)
        cur = exp_short(s, sig)
        nxt = exp_short(s_next, sig_next)
        gain_jf = Wp * (cur - nxt) / D[:, None]                 # (P, F)
        value = a @ gain_jf                                      # (F,)
        cost = store.unit_cost * (s_next - s)
        with np.errstate(divide="ignore", invalid="ignore"):
            roi = np.where(eligible & (cost > 0), value / cost, -np.inf)
        f = int(np.argmax(roi))
        if not np.isfinite(roi[f]) or value[f] <= 1e-7:
            break

        before = match_one(store, s, target)
        helps = [
            {"code": store.codes[P[q]], "title": store.titles[P[q]], "gain": float(gain_jf[q, f])}
            for q in np.argsort(-gain_jf[:, f])
            if q != 0 and gain_jf[q, f] > 1e-4
        ][:3]
        frm = float(s[f])
        s[f], sig[f] = s_next[f], sig_next[f]
        after = match_one(store, s, target)
        cum += float(cost[f])
        out_steps.append(
            {
                "step": n,
                "key": store.feat_keys[f],
                "name": store.feat_name[f],
                "kind": store.feat_kind[f],
                "from_level": frm,
                "to_level": float(s[f]),
                "effort": float(cost[f]),
                "cumulative_effort": cum,
                "gain_target": after - before,
                "portfolio_value": float(value[f]),
                "roi": float(roi[f]),
                "match_after": after,
                "also_helps": helps,
            }
        )
        curve.append({"effort": cum, "match": after})

    m0, m1 = match_all(store, s_start), match_all(store, s)
    newly = np.where(allowed & (m0 < READY_THRESHOLD) & (m1 >= READY_THRESHOLD))[0]
    return {
        "target": {"code": store.codes[target], "title": store.titles[target]},
        "match_before": match_one(store, s_start, target),
        "match_after": match_one(store, s, target),
        "total_effort": cum,
        "steps": out_steps,
        "curve": curve,
        "portfolio": [{"code": store.codes[j], "title": store.titles[j], "weight": float(w)} for j, w in zip(P, a)],
        "unlocked": {
            "count": int(len(newly)),
            "examples": [{"code": store.codes[i], "title": store.titles[i], "match": float(m1[i])} for i in newly[:5]],
        },
    }


def naive_plan_curve(store: Store, p: Profile, target: int, budget: float, step_effort: float = 0.5) -> list[dict]:
    """Baseline for evaluation: close the largest raw gaps first, ignoring cost and nearby jobs.

    Each pick fully closes the biggest remaining trainable gap w * (r - s); we stop when the budget runs out.
    """
    r, w = store.R[target], store.W[target]
    s = p.level.copy()
    cum = 0.0
    curve = [{"effort": 0.0, "match": match_one(store, s, target)}]
    while True:
        raw = np.where(store.trainable, w * np.maximum(0.0, r - s), 0.0)
        f = int(np.argmax(raw))
        if raw[f] <= 1e-9:
            break
        cost = float(store.unit_cost[f] * (r[f] - s[f]))
        if cum + cost > budget:
            # partial progress on the last pick keeps the comparison fair at an exact budget
            frac = (budget - cum) / cost if cost > 0 else 0
            s[f] += (r[f] - s[f]) * max(0.0, frac)
            cum = budget
            curve.append({"effort": cum, "match": match_one(store, s, target)})
            break
        s[f] = r[f]
        cum += cost
        curve.append({"effort": cum, "match": match_one(store, s, target)})
        if cum >= budget:
            break
    return curve
