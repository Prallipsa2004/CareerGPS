"""Data pipeline: O*NET Excel files -> compact, versioned artifacts.

    python -m careergps.pipeline.build [--raw data/raw] [--out artifacts] [--skip-model]

Outputs (all deterministic for the same inputs):
    artifacts/model.npz   R, W, SE matrices (jobs x features) + PCA map coordinates
    artifacts/meta.json   features, jobs, tool dictionary, data hash, build stats
    artifacts/texts.json  per-job alternate titles (training text for the role model)
    artifacts/role_model.joblib   trained title -> occupation classifier (unless --skip-model)

Modelling decisions (see constants.py):
    r = LV / 7                  required proficiency in [0, 1]
    w = (IM - 1) / 4            importance weight in [0, 1]
    se = SE(LV) / 7             sampling uncertainty of the requirement
    * "Not Relevant" = Y        -> r = 0, w = 0 (descriptor does not apply to the job)
    * "Recommend Suppress" = Y  -> keep the value but widen se (do NOT drop: Knowledge loses ~10% of rows)
    * missing SE                -> median SE of that kind x 1.5, counted and reported
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from careergps.constants import (
    ABILITY_GROUPS,
    IM_MAX,
    IM_MIN,
    IMPUTED_SE_MULT,
    LV_MAX,
    SE_FLOOR,
    SUPPRESSED_SE_MULT,
    TOOL_REQUIRED_LEVEL,
    TOOL_SHARE,
)

log = logging.getLogger("careergps.build")

LEVEL_FILES = {
    "essential": "Essential Skills.xlsx",
    "transfer": "Transferable Skills.xlsx",
    "knowledge": "Knowledge.xlsx",
    "ability": "Abilities.xlsx",
}
OTHER_FILES = ["Occupation Data.xlsx", "Software Skills.xlsx", "Job Titles.xlsx", "Sample of Reported Titles.xlsx"]
CODE = "O*NET-SOC Code"


def _sha256(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _ability_group(element_id: str) -> str:
    for prefix, group in ABILITY_GROUPS.items():
        if element_id.startswith(prefix):
            return group
    return "other"


def _read_level_file(path: Path, kind: str) -> tuple[pd.DataFrame, dict]:
    """Return a frame indexed by (job, element_id) with r, w, se plus stats."""
    df = pd.read_excel(path)
    df["supp"] = df["Recommend Suppress"].eq("Y")
    df["nr"] = df["Not Relevant"].eq("Y")
    lv = df[df["Scale ID"] == "LV"].set_index([CODE, "Element ID"])
    im = df[df["Scale ID"] == "IM"].set_index([CODE, "Element ID"])
    out = pd.DataFrame(
        {
            "name": lv["Element Name"],
            "lv": lv["Data Value"],
            "se": lv["Standard Error"],
            "supp": lv["supp"],
            "nr": lv["nr"],
        }
    ).join(im["Data Value"].rename("im"), how="inner")
    out["nr"] = out["nr"] | im["Not Relevant"].eq("Y").reindex(out.index).fillna(False)

    median_se = float(out["se"].median())
    n_missing = int(out["se"].isna().sum())
    out["se"] = out["se"].fillna(median_se * IMPUTED_SE_MULT)
    n_supp = int(out["supp"].sum())
    out.loc[out["supp"], "se"] *= SUPPRESSED_SE_MULT
    n_nr = int(out["nr"].sum())

    r = (out["lv"] / LV_MAX).clip(0, 1)
    w = ((out["im"] - IM_MIN) / (IM_MAX - IM_MIN)).clip(0, 1)
    se = (out["se"] / LV_MAX).clip(lower=SE_FLOOR)
    r = r.where(~out["nr"], 0.0)
    w = w.where(~out["nr"], 0.0)
    res = pd.DataFrame({"name": out["name"], "r": r, "w": w, "se": se})
    stats = {"rows": int(len(out)), "se_imputed": n_missing, "suppressed_widened": n_supp, "not_relevant_zeroed": n_nr}
    return res, stats


def build(raw: Path, out: Path, train_model: bool = True) -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    needed = [raw / f for f in list(LEVEL_FILES.values()) + OTHER_FILES]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw O*NET files: {missing}")

    occ = pd.read_excel(raw / "Occupation Data.xlsx")
    occ_map = occ.set_index(CODE)[["Title", "Description"]].to_dict("index")

    # ---- level descriptors -------------------------------------------------
    frames, feature_rows, stats = [], [], {}
    for kind, fname in LEVEL_FILES.items():
        log.info("reading %s", fname)
        res, st = _read_level_file(raw / fname, kind)
        stats[kind] = st
        res = res.reset_index().rename(columns={"level_0": CODE})
        res["kind"] = kind
        frames.append(res)
        elems = res.drop_duplicates("Element ID")[["Element ID", "name"]]
        for _, row in elems.iterrows():
            feature_rows.append(
                {
                    "key": f"{kind}:{row['name']}",
                    "kind": kind,
                    "name": row["name"],
                    "element_id": row["Element ID"],
                    "group": _ability_group(row["Element ID"]) if kind == "ability" else kind,
                }
            )
    long = pd.concat(frames, ignore_index=True)
    jobs = sorted(set(long[CODE]))
    jobs = [j for j in jobs if j in occ_map]
    jidx = {j: i for i, j in enumerate(jobs)}
    fidx = {f["key"]: i for i, f in enumerate(feature_rows)}

    n_lv = len(feature_rows)
    long["key"] = long["kind"] + ":" + long["name"]
    long = long[long[CODE].isin(jidx)]
    ji = long[CODE].map(jidx).to_numpy()
    fi = long["key"].map(fidx).to_numpy()

    # ---- tools ---------------------------------------------------------------
    sw = pd.read_excel(raw / "Software Skills.xlsx")
    sw["hot"] = sw["Hot Technology"].eq("Y")
    sw["dem"] = sw["In Demand"].eq("Y")
    tool_dict: dict[str, dict] = {}
    for tool, g in sw.groupby("Workplace Example"):
        tool_dict[str(tool)] = {
            "cats": sorted(set(g["Element Name"])),
            "hot": bool(g["hot"].any()),
            "demand": bool(g["dem"].any()),
            "jobs": int(g[CODE].nunique()),
        }
    sw_feat = sw[(sw["hot"] | sw["dem"]) & sw[CODE].isin(jidx)].copy()
    sw_feat["w"] = 0.5 + 0.25 * sw_feat["hot"] + 0.25 * sw_feat["dem"]
    sw_feat = sw_feat.groupby([CODE, "Workplace Example"], as_index=False)["w"].max()
    tool_names = sorted(sw_feat["Workplace Example"].unique())
    for t in tool_names:
        feature_rows.append(
            {"key": f"tool:{t}", "kind": "tool", "name": t, "element_id": "tool", "group": "tool"}
        )
    n_total = len(feature_rows)
    tidx = {t: n_lv + i for i, t in enumerate(tool_names)}

    # ---- dense matrices --------------------------------------------------------
    J = len(jobs)
    R = np.zeros((J, n_total), dtype=np.float32)
    W = np.zeros((J, n_total), dtype=np.float32)
    SE = np.full((J, n_total), SE_FLOOR, dtype=np.float32)
    R[ji, fi] = long["r"].to_numpy(dtype=np.float32)
    W[ji, fi] = long["w"].to_numpy(dtype=np.float32)
    SE[ji, fi] = long["se"].to_numpy(dtype=np.float32)
    tji = sw_feat[CODE].map(jidx).to_numpy()
    tfi = sw_feat["Workplace Example"].map(tidx).to_numpy()
    R[tji, tfi] = TOOL_REQUIRED_LEVEL
    W[tji, tfi] = sw_feat["w"].to_numpy(dtype=np.float32)
    SE[tji, tfi] = SE_FLOOR

    # Cap the tool block: tools carry at most TOOL_SHARE of each job's total requirement mass.
    lev_mass = (R[:, :n_lv] * W[:, :n_lv]).sum(axis=1)
    tool_mass = (R[:, n_lv:] * W[:, n_lv:]).sum(axis=1)
    cap = TOOL_SHARE / (1.0 - TOOL_SHARE) * lev_mass
    factor = np.where(tool_mass > 0, np.minimum(1.0, cap / np.maximum(tool_mass, 1e-9)), 1.0).astype(np.float32)
    W[:, n_lv:] *= factor[:, None]
    stats["tool_cap"] = {
        "jobs_scaled_down": int((factor < 1.0).sum()),
        "median_factor": float(np.median(factor[tool_mass > 0])),
    }

    # ---- 2-D map of the occupation space (PCA over level descriptors only) -----
    pca = PCA(n_components=2, random_state=0)
    xy = pca.fit_transform(R[:, :n_lv])
    log.info("PCA explained variance: %s", pca.explained_variance_ratio_.round(3).tolist())

    # ---- text for the role model -------------------------------------------------
    jt = pd.concat(
        [
            pd.read_excel(raw / "Job Titles.xlsx")[[CODE, "Job Title"]].rename(columns={"Job Title": "t"}),
            pd.read_excel(raw / "Sample of Reported Titles.xlsx")[[CODE, "Reported Job Title"]].rename(
                columns={"Reported Job Title": "t"}
            ),
        ]
    ).dropna()
    jt = jt[jt[CODE].isin(jidx)]
    texts: dict[str, list[str]] = {}
    for code in jobs:
        titles = {occ_map[code]["Title"]}
        titles.update(jt.loc[jt[CODE] == code, "t"].astype(str).str.strip())
        texts[code] = sorted(t for t in titles if t)

    meta = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_sha256": _sha256(needed),
        "counts": {"jobs": J, "features": n_total, "level_features": n_lv, "tools": len(tool_names)},
        "occupations_in_source": int(len(occ)),
        "occupations_without_level_data": int(len(occ) - J),
        "stats": stats,
        "pca_explained_variance": pca.explained_variance_ratio_.round(4).tolist(),
        "features": feature_rows,
        "jobs": [
            {
                "code": c,
                "title": occ_map[c]["Title"],
                "description": occ_map[c]["Description"],
                "x": float(xy[i, 0]),
                "y": float(xy[i, 1]),
            }
            for i, c in enumerate(jobs)
        ],
        "pca": {"mean": pca.mean_.tolist(), "components": pca.components_.tolist()},
        "tools": tool_dict,
    }
    np.savez_compressed(out / "model.npz", R=R, W=W, SE=SE)
    (out / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    (out / "texts.json").write_text(json.dumps(texts, separators=(",", ":")))

    if train_model:
        from careergps.nlp.roles import RoleModel

        RoleModel.train(texts).save(out / "role_model.joblib")

    log.info("built %d jobs x %d features in %.1fs", J, n_total, time.time() - t0)
    return meta["counts"] | {"seconds": round(time.time() - t0, 1)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--skip-model", action="store_true")
    a = ap.parse_args()
    print(json.dumps(build(Path(a.raw), Path(a.out), train_model=not a.skip_model), indent=2))


if __name__ == "__main__":
    main()
