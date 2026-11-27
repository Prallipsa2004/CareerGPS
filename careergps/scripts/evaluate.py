from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from careergps.engine import baselines, gaps, gps, roi
from careergps.engine import gps as gps_mod
from careergps.engine.profile import Profile
from careergps.nlp.resume import ResumeInferer
from careergps.nlp.roles import flatten, make_pipeline
from careergps.store import Store

SEED = 42


def _topk_hits(pipe, xs, ys, k=5):
    scores = pipe.decision_function(xs)
    classes = pipe.named_steps["svc"].classes_
    top = np.argsort(-scores, axis=1)[:, :k]
    y = np.asarray(ys)
    return (classes[top[:, 0]] == y), (classes[top] == y[:, None]).any(axis=1)


def _typo(q: str, rng) -> str:
    if len(q) < 4:
        return q
    i = int(rng.integers(1, len(q) - 1))
    return q[:i] + q[i + 1 :]


def _knn_hits(pipe, X_tr, y_tr, xs, ys, chunk=400):
    vec = pipe.named_steps["tfidf"]
    A = vec.transform(X_tr).tocsr()
    y_tr = np.asarray(y_tr)
    hit1 = hit5 = 0
    for s in range(0, len(xs), chunk):
        B = vec.transform(xs[s : s + chunk])
        sims = (B @ A.T).toarray()
        nn = np.argsort(-sims, axis=1)[:, :40]
        for row, y in zip(nn, ys[s : s + chunk]):
            order = list(dict.fromkeys(y_tr[row]))[:5]
            hit1 += order[0] == y
            hit5 += y in order
    return hit1 / len(xs), hit5 / len(xs)


def eval_role_search(texts, quick, save_path: Path | None):
    t0 = time.time()
    xs, ys = flatten(texts)
    X_tr, X_te, y_tr, y_te = train_test_split(xs, ys, test_size=0.2, random_state=SEED)
    grid = [dict(C=1.0, min_df=1)] if quick else [dict(C=0.5, min_df=1), dict(C=1.0, min_df=1), dict(C=1.0, min_df=2)]
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.125, random_state=SEED)
    tuning = []
    for cfg in grid:
        p = make_pipeline(**cfg).fit(X_fit, y_fit)
        h1, h5 = _topk_hits(p, X_val, y_val)
        tuning.append({**cfg, "val_top1": float(h1.mean()), "val_top5": float(h5.mean())})
    best = max(tuning, key=lambda r: (r["val_top1"], r["val_top5"]))
    cfg = {k: best[k] for k in ("C", "min_df")}
    final = make_pipeline(**cfg).fit(X_tr, y_tr)
    h1, h5 = _topk_hits(final, X_te, y_te)
    rng = np.random.default_rng(SEED)
    t_te = [_typo(q, rng) for q in X_te]
    th1, th5 = _topk_hits(final, t_te, y_te)
    reachable = np.isin(np.asarray(y_te), np.asarray(y_tr))
    knn1, knn5 = _knn_hits(final, X_tr, y_tr, X_te, y_te)
    n_classes = len(set(ys))
    out = {
        "pairs": len(xs), "classes": n_classes, "train": len(X_tr), "test": len(X_te),
        "chosen_config": cfg, "tuning": tuning,
        "top1": float(h1.mean()), "top5": float(h5.mean()),
        "top1_reachable_only": float(h1[reachable].mean()), "top5_reachable_only": float(h5[reachable].mean()),
        "share_test_labels_unseen_in_train": float(1 - reachable.mean()),
        "typo_top1": float(th1.mean()), "typo_top5": float(th5.mean()),
        "baseline_random_top1": 1.0 / n_classes, "baseline_random_top5": 5.0 / n_classes,
        "baseline_1nn_top1": float(knn1), "baseline_1nn_top5": float(knn5),
    }
    if save_path is not None:
        shipped = make_pipeline(**cfg).fit(xs, ys)
        import joblib
        joblib.dump(shipped, save_path, compress=3)
        out["shipped_model_bytes"] = save_path.stat().st_size
    out["seconds"] = round(time.time() - t0, 1)
    return out


def eval_invariants(S: Store, rng):
    perfect = all(abs(gaps.match_one(S, Profile.from_job(S, j).level, j) - 1.0) < 1e-6 for j in range(S.n_jobs))
    zero = bool(np.allclose(gaps.match_all(S, np.zeros(S.n_features, dtype=np.float32)), 0.0))
    viol = 0
    n = 2000
    for _ in range(n):
        j = int(rng.integers(S.n_jobs))
        s = rng.uniform(0, 1, S.n_features).astype(np.float32)
        f = int(rng.integers(S.n_features))
        b = gaps.match_one(S, s, j)
        s[f] = min(1.0, s[f] + 0.25)
        viol += gaps.match_one(S, s, j) < b - 1e-9
    return {"perfect_profile_scores_1_on_all_jobs": bool(perfect), "empty_profile_scores_0": zero,
            "monotonicity_trials": n, "monotonicity_violations": int(viol),
            "pass_rate": 1.0 if (perfect and zero and viol == 0) else 0.0}


def eval_uncertainty(S: Store, rng, n=200):
    rho, top10_not_confirmed, uncertain_share = [], [], []
    for _ in range(n):
        j = int(rng.integers(S.n_jobs))
        p = Profile.from_entries(S, {k: (float(rng.uniform(0, 1)), "manual") for k in S.feat_keys})
        a = gaps.analyze(S, p, j, draws=50)
        rows = a["gaps"]
        if len(rows) < 8:
            continue
        rho.append(spearmanr([g["gap"] for g in rows], [g["expected_gap"] for g in rows]).statistic)
        by_point = sorted(rows, key=lambda g: -g["gap"])[:10]
        top10_not_confirmed.append(np.mean([g["label"] != "confirmed" for g in by_point]))
        uncertain_share.append(np.mean([g["label"] == "uncertain" for g in rows]))
    return {"pairs": len(rho), "mean_spearman_point_vs_expected_gap": float(np.mean(rho)),
            "share_of_top10_point_gaps_not_confirmed": float(np.mean(top10_not_confirmed)),
            "mean_share_of_gaps_labelled_uncertain": float(np.mean(uncertain_share))}


def _beginner(S, rng):
    idx = rng.choice(S.n_level, 10, replace=False)
    return Profile.from_entries(S, {S.feat_keys[i]: (float(rng.uniform(0, 0.5)), "manual") for i in idx})


def eval_roi(S: Store, rng, n=100, cap=20.0):
    exp_gain, pt_gain, wins_exp, wins_pt, tot = [], [], 0, 0, 0
    for _ in range(n):
        j = int(rng.integers(S.n_jobs))
        p = _beginner(S, rng)
        plan = roi.plan(S, p, j, breadth=0.0, steps=40)
        s, sig, spent = baselines.plan_levels(S, p, plan, cap)
        if spent <= 0:
            continue
        ns, nsig = baselines.naive_levels(S, p, j, spent)
        e_o, e_n = baselines.expected_match(S, s, sig, j), baselines.expected_match(S, ns, nsig, j)
        p_o, p_n = gaps.match_one(S, s, j), gaps.match_one(S, ns, j)
        tot += 1
        exp_gain.append(e_o - e_n); pt_gain.append(p_o - p_n)
        wins_exp += e_o > e_n + 1e-9; wins_pt += p_o > p_n + 1e-9
    unlocked = {}
    for b in (0.0, 0.35):
        c, g_t, g_o = [], [], []
        r2 = np.random.default_rng(SEED + 1)
        for _ in range(60):
            a, j = (int(x) for x in r2.choice(S.n_jobs, 2, replace=False))
            p = Profile.from_job(S, a)
            p.level = (p.level * 0.8).astype(np.float32)
            pl = roi.plan(S, p, j, breadth=b, steps=12)
            s, _, _ = baselines.plan_levels(S, p, pl, 1e9)
            m0, m1 = gaps.match_all(S, p.level), gaps.match_all(S, s)
            c.append(pl["unlocked"]["count"])
            g_t.append(m1[j] - m0[j])
            near = [S.codes.index(x["code"]) for x in pl["portfolio"] if x["code"] != S.codes[j]]
            g_o.append(float(np.mean(m1[near] - m0[near])) if near else 0.0)
        unlocked[str(b)] = {"mean_jobs_pushed_to_ready": float(np.mean(c)),
                            "mean_target_gain_pp": float(np.mean(g_t) * 100),
                            "mean_nearby_job_gain_pp": float(np.mean(g_o) * 100)}
    return {
        "pairs": tot, "budget_cap_effort_points": cap,
        "expected_match": {"roi_win_share": wins_exp / tot, "mean_gain_pp": float(np.mean(exp_gain) * 100),
                           "worst_pp": float(np.min(exp_gain) * 100)},
        "point_match": {"roi_win_share": wins_pt / tot, "mean_gain_pp": float(np.mean(pt_gain) * 100),
                        "worst_pp": float(np.min(pt_gain) * 100)},
        "breadth_ablation": unlocked,
    }


def eval_gps(S: Store, rng, n=200):
    sav, hops, ms, never_worse = [], [], [], True
    pairs = [tuple(int(x) for x in rng.choice(S.n_jobs, 2, replace=False)) for _ in range(n)]
    for a, b in pairs:
        t = time.perf_counter()
        r = gps.route(S, Profile.from_job(S, a), b)
        ms.append((time.perf_counter() - t) * 1000)
        sav.append(r["saving_vs_direct"]); hops.append(r["best"]["stops"])
        never_worse &= r["best"]["total_cost"] <= r["direct_cost"] + 1e-6
    sav = np.array(sav)
    return {"pairs": n, "never_costlier_than_direct": bool(never_worse),
            "share_at_least_10pct_cheaper": float((sav >= 0.10).mean()), "mean_saving": float(sav.mean()),
            "median_saving": float(np.median(sav)), "mean_stops": float(np.mean(hops)),
            "multi_stop_share": float((np.array(hops) > 0).mean()),
            "latency_ms_median": float(np.median(ms)), "latency_ms_p95": float(np.percentile(ms, 95))}


def eval_sensitivity(S: Store, rng, n=60):
    pairs = [tuple(int(x) for x in rng.choice(S.n_jobs, 2, replace=False)) for _ in range(n)]
    def run():
        return [gps.route(S, Profile.from_job(S, a), b) for a, b in pairs]
    base = run()
    base_mid = [tuple(h["code"] for h in r["best"]["hops"][:-1]) for r in base]
    out = {}
    for name, attr, mult in [("hop_overhead x0.5", "HOP_OVERHEAD", 0.5), ("hop_overhead x1.5", "HOP_OVERHEAD", 1.5),
                             ("on_the_job_allowance x0.5", "ON_THE_JOB_ALLOWANCE", 0.5),
                             ("on_the_job_allowance x1.5", "ON_THE_JOB_ALLOWANCE", 1.5)]:
        orig = getattr(gps_mod, attr)
        setattr(gps_mod, attr, orig * mult)
        try:
            alt = run()
        finally:
            setattr(gps_mod, attr, orig)
        mids = [tuple(h["code"] for h in r["best"]["hops"][:-1]) for r in alt]
        out[name] = {"same_route_share": float(np.mean([a == b for a, b in zip(base_mid, mids)])),
                     "mean_saving": float(np.mean([r["saving_vs_direct"] for r in alt]))}
    out["baseline_mean_saving"] = float(np.mean([r["saving_vs_direct"] for r in base]))
    return out


def eval_resumes(S: Store, texts, synonyms, path: Path):
    items = json.loads(path.read_text())["resumes"]
    ri = ResumeInferer(S, texts, synonyms)
    h1 = h3 = 0
    misses = []
    for it in items:
        roles = ri.infer(it["text"])["top_roles"]
        fam = [r["code"][:2] for r in roles]
        h1 += fam[0] == it["family"]; h3 += it["family"] in fam[:3]
        if fam[0] != it["family"]:
            misses.append({"label": it["label"], "expected_family": it["family"], "got": roles[0]["title"]})
    fams = [i["family"] for i in items]
    return {"resumes": len(items), "family_top1": h1 / len(items), "family_top3": h3 / len(items),
            "chance_majority_family": max(fams.count(f) for f in set(fams)) / len(items), "top1_misses": misses,
            "caveat": "resumes were written by the author in typical resume language; real resumes are noisier"}


def pct(x): return f"{x * 100:.1f}%"


def to_markdown(r: dict) -> str:
    L = ["# CareerGPS evaluation\n", f"Data hash `{r['data_sha256'][:16]}`, built {r['built_at']}. Seed {SEED}. "
         "Results describe model behaviour on O*NET benchmark data, not real-world career outcomes.\n"]
    if "role_search" in r:
        s = r["role_search"]
        L += ["## Role search (title to occupation)\n",
              f"{s['pairs']} unique titles, {s['classes']} occupations; 80/20 split ({s['train']} train, {s['test']} test). "
              f"Chosen config {s['chosen_config']} (tuned on a validation slice of train only).\n",
              "| Model | Top-1 | Top-5 |", "| --- | --- | --- |",
              f"| TF-IDF + LinearSVC | {pct(s['top1'])} | {pct(s['top5'])} |",
              f"| same, one typo per query | {pct(s['typo_top1'])} | {pct(s['typo_top5'])} |",
              f"| 1-nearest-neighbour, same features | {pct(s['baseline_1nn_top1'])} | {pct(s['baseline_1nn_top5'])} |",
              f"| random | {pct(s['baseline_random_top1'])} | {pct(s['baseline_random_top5'])} |\n",
              f"{pct(s['share_test_labels_unseen_in_train'])} of test titles belong to an occupation with no training title, "
              f"so they cannot be predicted; on the rest top-1 is {pct(s['top1_reachable_only'])} and top-5 {pct(s['top5_reachable_only'])}. "
              f"Training and evaluation took {s['seconds']} s.\n"]
        L += ["Tuning (validation slice):\n", "| C | min_df | val top-1 | val top-5 |", "| --- | --- | --- | --- |"]
        L += [f"| {t['C']} | {t['min_df']} | {pct(t['val_top1'])} | {pct(t['val_top5'])} |" for t in s["tuning"]]
        if "shipped_model_bytes" in s:
            L += [f"\nShipped model size: {s['shipped_model_bytes'] / 1e6:.1f} MB.\n"]
    i = r["invariants"]
    L += ["\n## Gap engine invariants\n", f"- Perfect profile scores 1.0 on all jobs: **{i['perfect_profile_scores_1_on_all_jobs']}**",
          f"- Empty profile scores 0.0: **{i['empty_profile_scores_0']}**",
          f"- Raising a skill never lowers the score: {i['monotonicity_violations']} violations in {i['monotonicity_trials']} trials\n"]
    u = r["uncertainty"]
    L += ["## Effect of modelling uncertainty\n", f"On {u['pairs']} random fully-assessed profile and job pairs: rank correlation between "
          f"point gap and expected gap {u['mean_spearman_point_vs_expected_gap']:.3f}; "
          f"{pct(u['share_of_top10_point_gaps_not_confirmed'])} of the ten biggest point gaps are not labelled confirmed; "
          f"{pct(u['mean_share_of_gaps_labelled_uncertain'])} of gaps are labelled uncertain.\n"]
    o = r["roi"]
    L += ["## Skill ROI vs largest-gap-first\n", f"{o['pairs']} random beginner-profile and job pairs, equal effort (up to {o['budget_cap_effort_points']} points), target only.\n",
          "| Scored by | ROI wins | Mean gain | Worst case |", "| --- | --- | --- | --- |",
          f"| Expected match (what ROI optimises) | {pct(o['expected_match']['roi_win_share'])} | {o['expected_match']['mean_gain_pp']:+.2f} pp | {o['expected_match']['worst_pp']:+.2f} pp |",
          f"| Point-estimate match | {pct(o['point_match']['roi_win_share'])} | {o['point_match']['mean_gain_pp']:+.2f} pp | {o['point_match']['worst_pp']:+.2f} pp |\n",
          "ROI deliberately prefers gaps that are likely to be real, so it is judged fairly by expected match. Judged by the point estimate the edge is small. Breadth ablation (12 steps, partially-prepared start profiles):\n",
          "| Breadth | Jobs pushed to ready | Target gain | Nearby-job gain |", "| --- | --- | --- | --- |"]
    L += [f"| {b} | {v['mean_jobs_pushed_to_ready']:.2f} | {v['mean_target_gain_pp']:.2f} pp | {v['mean_nearby_job_gain_pp']:.2f} pp |" for b, v in o["breadth_ablation"].items()]
    g = r["gps"]
    L += ["\n## Career GPS\n", f"{g['pairs']} random start (typical profile of a random job) and target pairs.\n",
          f"- Route never costlier than direct: **{g['never_costlier_than_direct']}**",
          f"- At least 10% cheaper than direct: {pct(g['share_at_least_10pct_cheaper'])}; mean saving {pct(g['mean_saving'])}, median {pct(g['median_saving'])}",
          f"- Routes with at least one stepping stone: {pct(g['multi_stop_share'])}; mean stops {g['mean_stops']:.2f}",
          f"- Latency: median {g['latency_ms_median']:.0f} ms, p95 {g['latency_ms_p95']:.0f} ms\n"]
    s2 = r["sensitivity"]
    L += ["Sensitivity to the effort constants:\n", "| Change | Same route as baseline | Mean saving |", "| --- | --- | --- |",
          f"| baseline | 100.0% | {pct(s2['baseline_mean_saving'])} |"]
    L += [f"| {k} | {pct(v['same_route_share'])} | {pct(v['mean_saving'])} |" for k, v in s2.items() if isinstance(v, dict)]
    rs = r["resumes"]
    L += ["\n## Resume to occupation family\n", f"{rs['resumes']} author-written resumes. Top-1 family {pct(rs['family_top1'])}, "
          f"top-3 {pct(rs['family_top3'])} (chance by majority family {pct(rs['chance_majority_family'])}). {rs['caveat']}.\n"]
    if rs["top1_misses"]:
        L += ["Top-1 misses:\n"] + [f"- {m['label']}: expected family {m['expected_family']}, got {m['got']}" for m in rs["top1_misses"]]
    L += ["\n## What this does not show\n", "No data links a plan or route to a real job outcome. The effort constants are modelling "
          "assumptions (see the sensitivity table). Quiz coverage is 8 areas."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--quick", action="store_true", help="skip hyper-parameter tuning")
    ap.add_argument("--save-model", action="store_true", help="retrain on all titles and overwrite role_model.joblib")
    ap.add_argument("--skip-role", action="store_true")
    a = ap.parse_args()
    art, data, out = Path(a.artifacts), Path(a.data), Path(a.out)
    out.mkdir(exist_ok=True)
    S = Store.load(art)
    texts = json.loads((art / "texts.json").read_text())
    synonyms = json.loads((data / "synonyms.json").read_text())
    rng = np.random.default_rng(SEED)
    res = {"data_sha256": S.meta["data_sha256"], "built_at": S.meta["built_at"], "seed": SEED}
    prev = out / "evaluation.json"
    if a.skip_role and prev.exists() and "role_search" in json.loads(prev.read_text()):
        res["role_search"] = json.loads(prev.read_text())["role_search"]
    if not a.skip_role:
        print("role search ..."); res["role_search"] = eval_role_search(texts, a.quick, art / "role_model.joblib" if a.save_model else None)
    print("invariants ..."); res["invariants"] = eval_invariants(S, rng)
    print("uncertainty ..."); res["uncertainty"] = eval_uncertainty(S, rng)
    print("roi ..."); res["roi"] = eval_roi(S, rng)
    print("gps ..."); res["gps"] = eval_gps(S, rng)
    print("sensitivity ..."); res["sensitivity"] = eval_sensitivity(S, rng)
    print("resumes ..."); res["resumes"] = eval_resumes(S, texts, synonyms, data / "eval_resumes.json")
    (out / "evaluation.json").write_text(json.dumps(res, indent=2))
    (out / "evaluation.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
