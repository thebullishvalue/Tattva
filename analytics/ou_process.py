"""
Tattva — Ornstein-Uhlenbeck estimation of the mispricing gap.
तत्त्व (Tattva) — "Principle / Essence"

ANALYTICS — OU parameters from an AR(1) regression with a Kendall (1954) /
Orcutt & Winokur (1969) first-order bias correction. Used by the Mūla engine
for the gap's full-history half-life and its decay projection.
"""

from __future__ import annotations

import numpy as np


def ornstein_uhlenbeck_estimate(
    series: np.ndarray,
    dt: float = 1.0,
) -> tuple[float, float, float]:
    """Estimate OU process parameters via AR(1) regression with a bias correction.

    Models: ``dx = θ(μ − x)dt + σdW``

    Uses the Kendall (1954) / Orcutt & Winokur (1969) first-order bias
    correction for the OLS AR(1) coefficient (additive: a_hat + (1+3a)/n),
    which is more robust near-unit-root than leaving the OLS estimate
    uncorrected.

    Parameters
    ----------
    series : np.ndarray
        Input time-series (typically residuals from the fair-value model).
    dt : float
        Time step (default 1.0 for daily data).

    Returns
    -------
    theta : float
        Mean-reversion speed.
    mu : float
        Equilibrium level.
    sigma : float
        Volatility.
    """
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]

    if len(x) < 20:
        if len(x) > 1:
            return 0.05, 0.0, max(float(np.std(x)), 1e-6)
        return 0.05, 0.0, 1.0

    x_lag = x[:-1]
    x_curr = x[1:]
    n = len(x_lag)

    sx = np.sum(x_lag)
    sy = np.sum(x_curr)
    sxx = np.dot(x_lag, x_lag)
    sxy = np.dot(x_lag, x_curr)

    denom = n * sxx - sx**2
    if abs(denom) < 1e-12:
        return 0.05, float(np.mean(x)), max(float(np.std(x)), 1e-6)

    a = (n * sxy - sx * sy) / denom
    a = np.clip(a, 1e-6, 0.999)

    # Kendall (1954, Biometrika 41) / Orcutt & Winokur (1969) first-order bias
    # correction. The OLS AR(1) coefficient is biased DOWNWARD:
    # E[a_hat] ~= a - (1+3a)/n, so the correction is ADDITIVE (a_hat + (1+3a)/n
    # moves the estimate back toward the true a). The correction here used to
    # SUBTRACT, which doubles the downward bias instead of removing it
    # (verified by simulation: at a=0.90, n=300, mean OLS a_hat=0.887; the
    # subtractive form yields 0.875 — further from 0.90 — while the additive
    # form yields 0.899). This also was not Andrews (1993) — that is a
    # quantile-table/simulation-based median-unbiased estimator, a different
    # (and more involved) method than this closed-form first-order correction.
    if a > 0.95:
        a_corrected = a + (1 + 3 * a) / n + 3 * (1 + 3 * a) / (n**2)
    else:
        a_corrected = a + (1 + 3 * a) / n

    a = np.clip(a_corrected, 0.0, 0.999)
    # The intercept that goes with the corrected slope: the line still passes
    # through the means. Keeping the uncorrected one scaled the equilibrium by
    # (1 - a_ols) / (1 - a), e.g. 0.077 for a true 0.05 at a = 0.995, n = 2400.
    b = (sy - a * sx) / n

    theta = -np.log(a) / dt if a > 1e-6 else 0.05
    mu = b / (1 - a) if abs(1 - a) > 1e-6 else float(np.mean(x))

    residuals = x_curr - a * x_lag - b
    sigma_sq = np.var(residuals)

    sigma = np.sqrt(max(sigma_sq * 2 * theta / max(1 - a**2, 0.001), 1e-12))

    return max(float(theta), 1e-4), float(mu), max(float(sigma), 1e-6)

