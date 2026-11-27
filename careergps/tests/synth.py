from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from careergps.nlp.roles import RoleModel

KINDS_CYCLE = ["essential", "transfer", "knowledge", "ability"]
ABILITY_GROUPS = ["cognitive", "psychomotor", "physical", "sensory"]
TOOLS = ["Python", "Git", "Docker", "Tableau", "Microsoft Excel", "Structured query language SQL"]
N_JOBS, N_LEVEL = 40, 32


def make_synthetic_artifacts(out: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    feats, ab = [], 0
    for i in range(N_LEVEL):
        kind = KINDS_CYCLE[i % 4]
        group = kind
        if kind == "ability":
            group = ABILITY_GROUPS[ab % 4]
            ab += 1
        feats.append({"key": f"{kind}:Feature {i}", "kind": kind, "name": f"Feature {i}", "element_id": f"x.{i}", "group": group})
    for t in TOOLS:
        feats.append({"key": f"tool:{t}", "kind": "tool", "name": t, "element_id": "tool", "group": "tool"})
    F = len(feats)

    R = rng.uniform(0.05, 0.95, (N_JOBS, F)).astype(np.float32)
    W = rng.uniform(0.1, 1.0, (N_JOBS, F)).astype(np.float32)
    R[:, N_LEVEL:] = np.where(rng.random((N_JOBS, len(TOOLS))) < 0.4, 0.6, 0.0)
    W[:, N_LEVEL:] = np.where(R[:, N_LEVEL:] > 0, 0.5, 0.0)
    zero = rng.random((N_JOBS, N_LEVEL)) < 0.1
    R[:, :N_LEVEL][zero] = 0.0
    W[:, :N_LEVEL][zero] = 0.0
    SE = rng.uniform(0.03, 0.2, (N_JOBS, F)).astype(np.float32)
    SE[:, N_LEVEL:] = 0.02

    codes = [f"00-{i:04d}.00" for i in range(N_JOBS)]
    xy = rng.normal(0, 1, (N_JOBS, 2))
    comps = rng.normal(0, 0.2, (2, N_LEVEL))
    meta = {
        "built_at": "2026-01-01T00:00:00Z",
        "data_sha256": "0" * 64,
        "counts": {"jobs": N_JOBS, "features": F, "level_features": N_LEVEL, "tools": len(TOOLS)},
        "occupations_in_source": N_JOBS + 3,
        "occupations_without_level_data": 3,
        "stats": {},
        "features": feats,
        "jobs": [{"code": c, "title": f"Job {i} worker", "description": f"Does the work of job {i} using skills.",
                  "x": float(xy[i, 0]), "y": float(xy[i, 1])} for i, c in enumerate(codes)],
        "pca": {"mean": [0.0] * N_LEVEL, "components": comps.tolist()},
        "tools": {t: {"cats": ["cat"], "hot": True, "demand": True, "jobs": 5} for t in TOOLS},
    }
    np.savez_compressed(out / "model.npz", R=R, W=W, SE=SE)
    (out / "meta.json").write_text(json.dumps(meta))
    texts = {c: [f"Job {i} worker", f"role number {i} alias", f"specialist {i}"] for i, c in enumerate(codes)}
    (out / "texts.json").write_text(json.dumps(texts))
    RoleModel.train(texts).save(out / "role_model.joblib")
    return out
