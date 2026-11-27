from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)
_MIN_SIGMA = 1e-6


def phi(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def combine_sigma(sigma_req: np.ndarray, sigma_student: np.ndarray) -> np.ndarray:
    return np.sqrt(np.square(sigma_req) + np.square(sigma_student))


def expected_shortfall(r: np.ndarray, s: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.maximum(sigma, _MIN_SIGMA)
    d = (r - s) / sigma
    return sigma * (phi(d) + d * ndtr(d))


def prob_gap_real(r: np.ndarray, s: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.maximum(sigma, _MIN_SIGMA)
    return ndtr((r - s) / sigma)


def label_gap(p: float, source: str) -> str:
    if source == "unassessed":
        return "unassessed"
    if p >= 0.85:
        return "confirmed"
    if p >= 0.60:
        return "likely"
    return "uncertain"
