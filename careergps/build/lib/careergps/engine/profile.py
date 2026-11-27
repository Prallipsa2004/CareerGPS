"""A person as a vector: level in [0, 1] per feature, plus how much we trust each value."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from careergps.constants import SIGMA_BY_SOURCE, UNASSESSED_PRIOR
from careergps.store import Store


@dataclass
class Profile:
    level: np.ndarray            # (F,) 0..1
    sigma: np.ndarray            # (F,) trust in the level (normalised units)
    source: list[str]            # (F,) evidence source per feature

    @classmethod
    def blank(cls, store: Store) -> Profile:
        f = store.n_features
        return cls(
            level=np.full(f, UNASSESSED_PRIOR, dtype=np.float32),
            sigma=np.full(f, SIGMA_BY_SOURCE["unassessed"], dtype=np.float32),
            source=["unassessed"] * f,
        )

    @classmethod
    def from_entries(cls, store: Store, entries: dict[str, tuple[float, str]]) -> Profile:
        """entries: feature_key -> (level 0..1, source). Unknown keys or sources raise ValueError."""
        p = cls.blank(store)
        for key, (level, source) in entries.items():
            if key not in store.feat_idx:
                raise ValueError(f"unknown feature: {key!r}")
            if source not in SIGMA_BY_SOURCE or source == "unassessed":
                raise ValueError(f"unknown source: {source!r}")
            if not (0.0 <= level <= 1.0):
                raise ValueError(f"level for {key!r} must be within 0..1")
            i = store.feat_idx[key]
            p.level[i] = level
            p.sigma[i] = SIGMA_BY_SOURCE[source]
            p.source[i] = source
        return p

    @classmethod
    def from_job(cls, store: Store, j: int) -> Profile:
        """A typical worker of occupation j: level = required level, trusted at the job-profile sigma."""
        p = cls.blank(store)
        relevant = store.W[j] > 0
        p.level = np.where(relevant, store.R[j], 0.0).astype(np.float32)
        p.sigma = np.full(store.n_features, SIGMA_BY_SOURCE["job-profile"], dtype=np.float32)
        p.source = ["job-profile"] * store.n_features
        return p

    def overlay(self, other: Profile) -> Profile:
        """Return a copy where every feature that `other` assessed replaces this profile's value."""
        out = self.copy()
        for i, src in enumerate(other.source):
            if src != "unassessed":
                out.level[i], out.sigma[i], out.source[i] = other.level[i], other.sigma[i], src
        return out

    def copy(self) -> Profile:
        return Profile(self.level.copy(), self.sigma.copy(), list(self.source))

    def assessed_mask(self) -> np.ndarray:
        return np.array([s != "unassessed" for s in self.source])

    def to_entries(self, store: Store) -> dict[str, dict]:
        return {
            store.feat_keys[i]: {"level": float(self.level[i]), "source": self.source[i]}
            for i in range(store.n_features)
            if self.source[i] != "unassessed"
        }
