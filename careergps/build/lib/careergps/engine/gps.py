"""Career GPS (UC3): lowest-effort route to a far-away job through stepping-stone jobs.

Nodes: start (the person), up to GPS_CANDIDATES waypoint jobs, and the target.
Edge cost A -> B = HOP_OVERHEAD + sum_f u_f * w_Bf * max(0, r_Bf - state_Af - tau)

* tau (ON_THE_JOB_ALLOWANCE): the part of a gap you close just by doing the job, so it needs no training.
* state_A = max(s0, r_A): what you can do after working in A (your own skills or A's typical profile).
  Because the state depends only on the node (and the fixed s0), plain Dijkstra stays valid.
* The direct edge start -> target always exists, so a route is never costlier than going direct.
"""
from __future__ import annotations

import heapq

import numpy as np

from careergps.constants import GPS_CANDIDATES, HOP_OVERHEAD, ON_THE_JOB_ALLOWANCE
from careergps.engine.gaps import match_one
from careergps.engine.profile import Profile
from careergps.store import Store

ALT_COST_SLACK = 1.25      # alternatives may cost at most 25% more than the best route
ALT_PROGRESS = 0.90        # ...and each intermediate must cut the remaining cost to <= 90% of going direct
ALT_MIN_READINESS = 0.60   # ...and the first stop must be a job you are already reasonably ready for


def _edge_costs(store: Store, state: np.ndarray, dest: np.ndarray) -> np.ndarray:
    """cost[a, b] for every state row a and destination job index b (jobs, not node ids)."""
    RB, WB = store.R[dest], store.W[dest]                           # (m, F)
    gap = np.maximum(0.0, RB[None, :, :] - state[:, None, :] - ON_THE_JOB_ALLOWANCE)   # (n, m, F)
    return HOP_OVERHEAD + (gap * (WB * store.unit_cost[None, :])[None, :, :]).sum(axis=2)


def _dijkstra(cost: np.ndarray, src: int, dst: int, banned: set[int]) -> tuple[float, list[int]]:
    n = cost.shape[0]
    dist = np.full(n, np.inf)
    prev = [-1] * n
    dist[src] = 0.0
    heap = [(0.0, src)]
    done = np.zeros(n, dtype=bool)
    while heap:
        d, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        if u == dst:
            break
        for v in range(n):
            if done[v] or v in banned or v == u:
                continue
            nd = d + cost[u, v]
            if nd < dist[v]:
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd, v))
    path, u = [], dst
    while u != -1:
        path.append(u)
        u = prev[u]
    return float(dist[dst]), path[::-1]


def route(
    store: Store,
    p: Profile,
    target: int,
    allowed: np.ndarray | None = None,
    n_candidates: int = GPS_CANDIDATES,
    alternatives: int = 2,
) -> dict:
    allowed = np.ones(store.n_jobs, dtype=bool) if allowed is None else allowed
    s0 = p.level
    U = store.unit_cost

    # estimated waypoint quality: effort start -> B plus effort B -> target, for every job at once
    states = np.maximum(s0[None, :], store.R)                                   # (J, F) state after working in each job
    to_job = HOP_OVERHEAD + (np.maximum(0.0, store.R - s0[None, :] - ON_THE_JOB_ALLOWANCE) * store.W * U[None, :]).sum(1)
    wt = store.W[target] * U
    to_target = HOP_OVERHEAD + (np.maximum(0.0, store.R[target][None, :] - states - ON_THE_JOB_ALLOWANCE) * wt[None, :]).sum(1)
    est = to_job + to_target
    est = np.where(allowed, est, np.inf)
    est[target] = np.inf
    cand = [int(i) for i in np.argsort(est)[:n_candidates] if np.isfinite(est[i])]

    # nodes: 0 = start, 1..c = candidates, last = target
    jobs_of_node = [-1] + cand + [target]
    n = len(jobs_of_node)
    state_rows = np.vstack([s0[None, :], states[cand]]) if cand else s0[None, :]
    dest_jobs = np.array(cand + [target], dtype=int)
    sub = _edge_costs(store, state_rows, dest_jobs)                           # (n-1, n-1) rows: start+cands; cols: cands+target
    cost = np.full((n, n), np.inf)
    cost[: n - 1, 1:] = sub
    # a candidate can't "move to itself"; target has no outgoing edges
    for i in range(1, n - 1):
        cost[i, i] = np.inf
    src, dst = 0, n - 1

    best_cost, best_path = _dijkstra(cost, src, dst, banned=set())
    direct_cost = float(cost[src, dst])

    # alternatives: banned-intermediate variants of the best route, plus cheapest single waypoints
    routes: dict[tuple, float] = {tuple(best_path): best_cost, (src, dst): direct_cost}
    for mid in best_path[1:-1]:
        c, pth = _dijkstra(cost, src, dst, banned={mid})
        routes.setdefault(tuple(pth), c)
    singles = sorted(range(1, n - 1), key=lambda x: cost[src, x] + cost[x, dst])[: max(4, alternatives + 2)]
    for x in singles:
        routes.setdefault((src, x, dst), float(cost[src, x] + cost[x, dst]))

    ranked = sorted(routes.items(), key=lambda kv: kv[1])
    chosen = [ranked[0]]
    seen_mids = {frozenset(ranked[0][0][1:-1])}
    for pth, c in ranked[1:]:
        mids = frozenset(pth[1:-1])
        if mids in seen_mids:
            continue
        # an alternative must be a real stepping stone: close to the best cost and making progress on the target
        if c > ALT_COST_SLACK * best_cost:
            continue
        if len(pth) > 2 and min(cost[x, dst] for x in pth[1:-1]) > ALT_PROGRESS * direct_cost:
            continue
        if len(pth) > 2 and match_one(store, s0, jobs_of_node[pth[1]]) < ALT_MIN_READINESS:
            continue
        seen_mids.add(mids)
        chosen.append((pth, c))
        if len(chosen) > alternatives:
            break

    def describe(path: tuple, total: float) -> dict:
        hops = []
        for a_node, b_node in zip(path[:-1], path[1:]):
            b_job = jobs_of_node[b_node]
            state = s0 if a_node == src else states[jobs_of_node[a_node]]
            r, w = store.R[b_job], store.W[b_job]
            need = np.maximum(0.0, r - state - ON_THE_JOB_ALLOWANCE) * w * U
            denom = float((r * w).sum())
            readiness = 1.0 - float((w * np.maximum(0.0, r - state)).sum()) / denom if denom > 0 else 0.0
            top = [
                {"key": store.feat_keys[i], "name": store.feat_name[i], "kind": store.feat_kind[i],
                 "from_level": float(state[i]), "to_level": float(r[i]), "effort": float(need[i])}
                for i in np.argsort(-need)[:3] if need[i] > 1e-6
            ]
            hops.append(
                {
                    "code": store.codes[b_job],
                    "title": store.titles[b_job],
                    "x": float(store.xy[b_job, 0]),
                    "y": float(store.xy[b_job, 1]),
                    "cost": float(cost[a_node, b_node]),
                    "training_effort": float(cost[a_node, b_node] - HOP_OVERHEAD),
                    "readiness_at_start": readiness,
                    "skills_to_add": top,
                }
            )
        return {"total_cost": float(total), "hops": hops, "stops": len(hops) - 1}

    saving = 1.0 - best_cost / direct_cost if direct_cost > 0 else 0.0
    start_xy = store.project(s0)
    return {
        "target": {"code": store.codes[target], "title": store.titles[target]},
        "start_xy": [float(start_xy[0]), float(start_xy[1])],
        "direct_cost": direct_cost,
        "best": describe(*chosen[0]),
        "alternatives": [describe(pth, c) for pth, c in chosen[1:]],
        "saving_vs_direct": float(saving),
        "candidates_considered": len(cand),
    }
