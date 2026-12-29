import numpy as np
import pandas as pd
import pytest

from si_forecast_lab.fits import (
    bootstrap_exponential,
    fit_exponential,
    fit_logistic,
    logistic_log10,
    record_envelope,
)


def synthetic_exponential(doubling_years=0.5, n=200, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(2010, 2026, n))
    slope = np.log10(2) / doubling_years
    y = 15.0 + slope * (t - 2010) + rng.normal(0, noise, n)
    return t, y, slope


def test_exponential_recovers_exact_slope_without_noise():
    t, y, slope = synthetic_exponential()
    fit = fit_exponential(t, y)
    assert fit.slope_oom_per_year == pytest.approx(slope, rel=1e-9)
    assert fit.doubling_time_years == pytest.approx(0.5, rel=1e-9)
    assert fit.doubling_time_months == pytest.approx(6.0, rel=1e-9)
    assert fit.r_squared == pytest.approx(1.0)


def test_exponential_recovers_slope_with_noise():
    t, y, slope = synthetic_exponential(doubling_years=1.5, noise=0.5)
    fit = fit_exponential(t, y)
    assert fit.slope_oom_per_year == pytest.approx(slope, rel=0.1)
    assert fit.doubling_time_months == pytest.approx(18.0, rel=0.1)


def test_bootstrap_interval_contains_true_doubling_time():
    t, y, _ = synthetic_exponential(doubling_years=0.5, noise=0.8, n=300)
    fit = bootstrap_exponential(t, y, n_boot=1000, seed=0)
    lo, hi = fit.doubling_time_months_ci
    assert lo < 6.0 < hi
    assert lo < fit.doubling_time_months < hi
    assert fit.n_boot == 1000


def test_bootstrap_is_reproducible_with_seed():
    t, y, _ = synthetic_exponential(noise=0.5)
    a = bootstrap_exponential(t, y, n_boot=300, seed=7)
    b = bootstrap_exponential(t, y, n_boot=300, seed=7)
    assert a.doubling_time_months_ci == b.doubling_time_months_ci


def test_decreasing_series_has_no_doubling_time():
    t = np.linspace(2000, 2020, 50)
    fit = fit_exponential(t, 30 - 0.2 * t)
    assert np.isinf(fit.doubling_time_years)


def test_too_few_points_raise():
    with pytest.raises(ValueError):
        fit_exponential([2000, 2001], [1, 2])


def test_logistic_recovers_known_parameters():
    t = np.linspace(1990, 2030, 160)
    true = dict(ceiling_span=12.0, rate=0.25, midpoint_year=2012.0, base=8.0)
    y = logistic_log10(t, **true)
    fit = fit_logistic(t, y)
    assert fit.ceiling_span == pytest.approx(true["ceiling_span"], rel=1e-3)
    assert fit.rate == pytest.approx(true["rate"], rel=1e-3)
    assert fit.midpoint_year == pytest.approx(true["midpoint_year"], abs=1e-2)
    assert fit.base == pytest.approx(true["base"], rel=1e-3)
    assert fit.ceiling_log10 == pytest.approx(20.0, rel=1e-3)
    assert fit.ceiling_identified
    assert fit.rmse < 1e-6


def test_logistic_recovers_parameters_with_noise():
    rng = np.random.default_rng(3)
    t = np.linspace(1990, 2030, 300)
    y = logistic_log10(t, 12.0, 0.25, 2012.0, 8.0) + rng.normal(0, 0.3, len(t))
    fit = fit_logistic(t, y)
    assert fit.midpoint_year == pytest.approx(2012.0, abs=1.0)
    assert fit.ceiling_log10 == pytest.approx(20.0, abs=0.5)


def test_logistic_reports_unidentified_ceiling_for_straight_growth_over_long_range():
    t = np.linspace(1950, 2026, 200)
    y = 2.0 + 0.33 * (t - 1950)
    fit = fit_logistic(t, y)
    assert not fit.ceiling_identified


def test_record_envelope_is_strictly_increasing():
    df = pd.DataFrame({"year": [2000, 2001, 2002, 2003, 2004], "training_compute_flop": [1.0, 5.0, 3.0, 5.0, 9.0]})
    env = record_envelope(df)
    assert list(env["training_compute_flop"]) == [1.0, 5.0, 9.0]
