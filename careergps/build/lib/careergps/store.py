"""Read-only in-memory view of the built artifacts. Loaded once at API startup."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from careergps.constants import KINDS


@dataclass
class Store:
    R: np.ndarray                 # (J, F) required proficiency 0..1
    W: np.ndarray                 # (J, F) importance weight 0..1
    SE: np.ndarray                # (J, F) sampling sigma of R (normalised)
    codes: list[str]
    titles: list[str]
    descriptions: list[str]
    xy: np.ndarray                # (J, 2) PCA map
    feat_keys: list[str]
    feat_kind: list[str]
    feat_name: list[str]
    feat_group: list[str]
    meta: dict
    pca_mean: np.ndarray
    pca_components: np.ndarray
    tools: dict = field(default_factory=dict)
    code_idx: dict = field(init=False)
    feat_idx: dict = field(init=False)
    unit_cost: np.ndarray = field(init=False)      # effort points per full 0..1 range
    trainable: np.ndarray = field(init=False)      # bool (F,)
    step: np.ndarray = field(init=False)           # normalised step size per feature
    n_level: int = field(init=False)

    def __post_init__(self):
        from careergps.constants import LEVEL_STEP, TOOL_STEP

        self.code_idx = {c: i for i, c in enumerate(self.codes)}
        self.feat_idx = {k: i for i, k in enumerate(self.feat_keys)}
        self.unit_cost = np.array([KINDS[k]["unit_cost"] for k in self.feat_kind], dtype=np.float32)
        self.trainable = np.array([KINDS[k]["trainable"] for k in self.feat_kind], dtype=bool)
        self.step = np.array([TOOL_STEP if k == "tool" else LEVEL_STEP for k in self.feat_kind], dtype=np.float32)
        self.n_level = int(self.meta["counts"]["level_features"])

    # ---- loading ----------------------------------------------------------------
    @classmethod
    def load(cls, artifact_dir: str | Path) -> Store:
        d = Path(artifact_dir)
        meta = json.loads((d / "meta.json").read_text())
        z = np.load(d / "model.npz")
        feats = meta["features"]
        jobs = meta["jobs"]
        return cls(
            R=z["R"].astype(np.float32),
            W=z["W"].astype(np.float32),
            SE=z["SE"].astype(np.float32),
            codes=[j["code"] for j in jobs],
            titles=[j["title"] for j in jobs],
            descriptions=[j["description"] for j in jobs],
            xy=np.array([[j["x"], j["y"]] for j in jobs], dtype=np.float32),
            feat_keys=[f["key"] for f in feats],
            feat_kind=[f["kind"] for f in feats],
            feat_name=[f["name"] for f in feats],
            feat_group=[f["group"] for f in feats],
            meta=meta,
            pca_mean=np.array(meta["pca"]["mean"], dtype=np.float32),
            pca_components=np.array(meta["pca"]["components"], dtype=np.float32),
            tools=meta["tools"],
        )

    # ---- helpers ----------------------------------------------------------------
    @property
    def n_jobs(self) -> int:
        return len(self.codes)

    @property
    def n_features(self) -> int:
        return len(self.feat_keys)

    def job(self, code: str) -> int:
        try:
            return self.code_idx[code]
        except KeyError as e:
            raise KeyError(f"unknown occupation code: {code}") from e

    def project(self, s: np.ndarray) -> np.ndarray:
        """Project a profile onto the 2-D map using the saved PCA (level descriptors only)."""
        return (s[: self.n_level] - self.pca_mean) @ self.pca_components.T

    def top_requirements(self, j: int, n: int = 8) -> list[dict]:
        score = self.R[j] * self.W[j]
        order = np.argsort(-score)[:n]
        return [
            {"key": self.feat_keys[i], "name": self.feat_name[i], "kind": self.feat_kind[i],
             "required": float(self.R[j, i]), "importance": float(self.W[j, i])}
            for i in order if score[i] > 0
        ]
