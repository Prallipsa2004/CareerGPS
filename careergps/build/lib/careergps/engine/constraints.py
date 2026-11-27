"""User-set limits on ability groups (and explicit exclusions). Never inferred from the person.

A job is excluded when, inside a capped ability group, any ability that matters (importance weight
>= IMPORTANCE_CUTOFF) requires a level above the cap.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from careergps.constants import ABILITY_GROUPS
from careergps.store import Store

IMPORTANCE_CUTOFF = 0.5
VALID_GROUPS = set(ABILITY_GROUPS.values())


@dataclass
class Constraints:
    limits: dict[str, float] = field(default_factory=dict)   # group -> max level 0..1
    exclude: set[str] = field(default_factory=set)           # occupation codes

    def validate(self) -> None:
        for g, v in self.limits.items():
            if g not in VALID_GROUPS:
                raise ValueError(f"unknown ability group: {g!r}; use one of {sorted(VALID_GROUPS)}")
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"limit for {g!r} must be within 0..1")


def allowed_mask(store: Store, c: Constraints | None) -> np.ndarray:
    """Boolean (J,) mask of jobs that satisfy the constraints."""
    mask = np.ones(store.n_jobs, dtype=bool)
    if c is None:
        return mask
    c.validate()
    groups = np.array(store.feat_group)
    for group, cap in c.limits.items():
        cols = np.where((groups == group) & (np.array(store.feat_kind) == "ability"))[0]
        if len(cols) == 0:
            continue
        too_demanding = (store.W[:, cols] >= IMPORTANCE_CUTOFF) & (store.R[:, cols] > cap)
        mask &= ~too_demanding.any(axis=1)
    for code in c.exclude:
        if code in store.code_idx:
            mask[store.code_idx[code]] = False
    return mask
