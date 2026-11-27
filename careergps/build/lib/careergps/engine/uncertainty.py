"""Normal-distribution helpers used by the gap engine and Skill ROI.

If a requirement R ~ N(r, sigma^2) and a person has level s, the shortfall is max(0, R - s).
Its expectation has a closed form (the "expected positive part" of a normal variable):

    E[max(0, R - s)] = sigma * (phi(d) + d * Phi(d)),   d = (r - s) / sigma

and P(R > s) = Phi(d).  phi / Phi are the standard normal density / CDF.
Library ref: scipy.special.ndtr is Phi.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)
_MIN_SIGMA = 1e-6


def phi(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def combine_sigma(sigma_req: np.ndarray, sigma_student: np.ndarray) -> np.ndarray:
    """R - S has variance sigma_r^2 + sigma_s^2 for independent R and S."""
    return np.sqrt(np.square(sigma_req) + np.square(sigma_student))


def expected_shortfall(r: np.ndarray, s: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.maximum(sigma, _MIN_SIGMA)
    d = (r - s) / sigma
    return sigma * (phi(d) + d * ndtr(d))


def prob_gap_real(r: np.ndarray, s: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.maximum(sigma, _MIN_SIGMA)
    return ndtr((r - s) / sigma)


def label_gap(p: float, source: str) -> str:
    """confirmed / likely / uncertain; 'unassessed' overrides because we have no evidence about the person."""
    if source == "unassessed":
        return "unassessed"
    if p >= 0.85:
        return "confirmed"
    if p >= 0.60:
        return "likely"
    return "uncertain"
