"""Growth curve fits for training compute over time.

Two models are fitted to log10 of training compute as a function of the
fractional publication year:

* Exponential: log10(C) = a + b * t. The doubling time is log10(2) / b.
  A confidence interval comes from a nonparametric bootstrap over models.
* Logistic (in log space): log10(C) = base + L / (1 + exp(-k * (t - t0))).
  This describes growth that slows toward a ceiling at base + L orders of
  magnitude. If the fitted midpoint lies far outside the observed years, the
  data only constrain the nearly linear part of the curve and the ceiling is
  reported as not identified.

Both models describe the past trend in the data. Neither is a forecast of
capabilities.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats
from scipy.optimize import OptimizeWarning, curve_fit

LOG10_2 = float(np.log10(2.0))
CEILING_MARGIN_OOM = 3.0


@dataclass
class ExponentialFit:
    n: int
    slope_oom_per_year: float
    intercept: float
    r_squared: float
    growth_factor_per_year: float
    doubling_time_years: float
    doubling_time_months: float
    slope_ci: tuple[float, float] | None = None
    doubling_time_months_ci: tuple[float, float] | None = None
    ci_level: float | None = None
    n_boot: int | None = None
    seed: int | None = None

    def predict_log10(self, t):
        return self.intercept + self.slope_oom_per_year * np.asarray(t, dtype=float)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LogisticFit:
    n: int
    ceiling_span: float  # L
    rate: float  # k
    midpoint_year: float  # t0
    base: float
    rmse: float
    ceiling_log10: float  # base + L
    ceiling_identified: bool
    converged: bool

    def predict_log10(self, t):
        return logistic_log10(np.asarray(t, dtype=float), self.ceiling_span, self.rate, self.midpoint_year, self.base)

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(t, y) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 3:
        raise ValueError("at least 3 finite observations are required")
    return t[ok], y[ok]


def fit_exponential(t, y) -> ExponentialFit:
    """Ordinary least squares of y = log10(compute) on t = year."""
    t, y = _clean(t, y)
    res = stats.linregress(t, y)
    slope = float(res.slope)
    doubling_years = LOG10_2 / slope if slope > 0 else float("inf")
    return ExponentialFit(
        n=int(len(t)),
        slope_oom_per_year=slope,
        intercept=float(res.intercept),
        r_squared=float(res.rvalue**2),
        growth_factor_per_year=float(10.0**slope),
        doubling_time_years=float(doubling_years),
        doubling_time_months=float(doubling_years * 12.0),
    )


def bootstrap_exponential(
    t,
    y,
    n_boot: int = 5000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> ExponentialFit:
    """Exponential fit with percentile bootstrap confidence intervals.

    Models are resampled with replacement, which treats each model as one
    observation and does not assume normally distributed residuals.
    """
    t, y = _clean(t, y)
    fit = fit_exponential(t, y)
    rng = np.random.default_rng(seed)
    n = len(t)
    slopes = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        tb, yb = t[idx], y[idx]
        if np.ptp(tb) == 0:
            slopes[i] = np.nan
            continue
        slopes[i] = np.polyfit(tb, yb, 1)[0]
    slopes = slopes[np.isfinite(slopes)]
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(slopes, [alpha, 1.0 - alpha])
    fit.slope_ci = (float(lo), float(hi))
    # A larger slope means a shorter doubling time, so the bounds swap.
    if lo > 0:
        fit.doubling_time_months_ci = (float(LOG10_2 / hi * 12.0), float(LOG10_2 / lo * 12.0))
    else:
        fit.doubling_time_months_ci = (float(LOG10_2 / hi * 12.0), float("inf"))
    fit.ci_level = ci_level
    fit.n_boot = int(len(slopes))
    fit.seed = seed
    return fit


def bootstrap_band(t, y, grid, n_boot: int = 2000, ci_level: float = 0.95, seed: int = 0):
    """Percentile bootstrap band for the fitted exponential line on ``grid``."""
    t, y = _clean(t, y)
    grid = np.asarray(grid, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(t)
    curves = np.empty((n_boot, len(grid)))
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        b, a = np.polyfit(t[idx], y[idx], 1)
        curves[i] = a + b * grid
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(curves, [alpha, 1.0 - alpha], axis=0)
    return lo, hi


def logistic_log10(t, ceiling_span, rate, midpoint_year, base):
    t = np.asarray(t, dtype=float)
    z = np.clip(-rate * (t - midpoint_year), -700, 700)
    return base + ceiling_span / (1.0 + np.exp(z))


def fit_logistic(t, y, identification_margin_years: float = 25.0) -> LogisticFit:
    """Fit a logistic curve to y = log10(compute).

    Several starting points are tried and the fit with the lowest residual sum
    of squares is kept. The ceiling counts as identified only if the fitted
    midpoint lies within the observed years extended by
    ``identification_margin_years`` and the optimizer converged.
    """
    t, y = _clean(t, y)
    t_min, t_max = float(t.min()), float(t.max())
    span = float(np.ptp(y)) or 1.0
    starts = [
        (span, 0.1, (t_min + t_max) / 2.0, float(y.min())),
        (span * 1.5, 0.2, t_max, float(y.min())),
        (span * 0.8, 0.05, t_min, float(y.min())),
        (span * 3.0, 0.03, t_max + 50.0, float(y.min()) - span),
    ]
    bounds = ([0.0, 1e-4, t_min - 500.0, -50.0], [1e6, 5.0, t_max + 500.0, 50.0])
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for p0 in starts:
            try:
                p, _ = curve_fit(logistic_log10, t, y, p0=p0, bounds=bounds, maxfev=100000)
            except (RuntimeError, ValueError):
                continue
            sse = float(np.sum((y - logistic_log10(t, *p)) ** 2))
            if best is None or sse < best[1]:
                best = (p, sse)
    if best is None:
        raise RuntimeError("logistic fit did not converge from any starting point")
    p, sse = best
    L, k, t0, base = (float(v) for v in p)
    # The ceiling is treated as identified only if the curve actually bends
    # over inside or near the observed years and the asymptote is not far
    # above the largest observed value. Otherwise the fit is a nearly
    # straight or still-accelerating segment and says nothing about a ceiling.
    ceiling = base + L
    identified = (
        (t_min - identification_margin_years) <= t0 <= (t_max + identification_margin_years)
        and ceiling <= float(y.max()) + CEILING_MARGIN_OOM
        and L < 1e3
    )
    return LogisticFit(
        n=int(len(t)),
        ceiling_span=L,
        rate=k,
        midpoint_year=t0,
        base=base,
        rmse=float(np.sqrt(sse / len(t))),
        ceiling_log10=base + L,
        ceiling_identified=bool(identified),
        converged=True,
    )


def rmse(y, y_hat) -> float:
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def record_envelope(df, year_col: str = "year", value_col: str = "training_compute_flop"):
    """Rows that set a new record for ``value_col`` in chronological order."""
    s = df.sort_values([year_col, value_col], kind="mergesort")
    prev_max = s[value_col].cummax().shift(1)
    is_record = prev_max.isna() | (s[value_col] > prev_max)
    return s[is_record].reset_index(drop=True)
