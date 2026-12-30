"""Tests for US Treasury Par-to-Zero Yield Curve bootstrapping and key-rate bumps."""

import numpy as np
import pytest

from credit_pricer.curve import (
    DEFAULT_KEY_RATE_TENORS,
    TreasuryYieldCurve,
    key_rate_tent_weight,
)
from credit_pricer.fred_client import default_offline_par_curve


@pytest.fixture
def sample_curve() -> TreasuryYieldCurve:
    return TreasuryYieldCurve.from_snapshot(default_offline_par_curve())


def test_bootstrapped_curve_reprices_all_par_treasuries_to_100(sample_curve: TreasuryYieldCurve):
    """Every semi-annual FRED par Treasury (1Y..30Y) must reprice to exact 100.000000."""
    for tenor in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]:
        par_y = float(sample_curve.par_yield(tenor, method="pchip"))
        n = int(round(tenor * 2))
        times = np.arange(1, n + 1, dtype=float) * 0.5
        cfs = np.full(n, 100.0 * par_y / 2.0)
        cfs[-1] += 100.0
        pv = float(np.dot(cfs, sample_curve.discount_factor(times)))
        assert pv == pytest.approx(100.0, abs=1e-10), f"Par repricing failed at {tenor}Y"


def test_discount_factors_positive_and_monotone(sample_curve: TreasuryYieldCurve):
    grid = np.linspace(0.0, 30.0, 121)
    dfs = np.asarray(sample_curve.discount_factor(grid))
    assert dfs[0] == pytest.approx(1.0)
    assert np.all(dfs > 0.0)
    assert np.all(np.diff(dfs) < 0.0)


def test_zero_rate_compounding_identities(sample_curve: TreasuryYieldCurve):
    tenors = np.array([0.5, 2.0, 5.0, 10.0, 30.0])
    r_semi = np.asarray(sample_curve.zero_rate(tenors, compounding="semi_annual"))
    r_ann = np.asarray(sample_curve.zero_rate(tenors, compounding="annual"))
    r_cont = np.asarray(sample_curve.zero_rate(tenors, compounding="continuous"))

    np.testing.assert_allclose((1.0 + r_semi / 2.0) ** 2, 1.0 + r_ann, rtol=1e-12)
    np.testing.assert_allclose(np.exp(r_cont), 1.0 + r_ann, rtol=1e-12)


def test_forward_rate_consistency(sample_curve: TreasuryYieldCurve):
    f_5_10 = sample_curve.forward_rate(5.0, 10.0, compounding="semi_annual")
    df5 = float(sample_curve.discount_factor(5.0))
    df10 = float(sample_curve.discount_factor(10.0))
    implied_df10 = df5 / ((1.0 + f_5_10 / 2.0) ** 10.0)
    assert implied_df10 == pytest.approx(df10, rel=1e-12)


def test_key_rate_tents_form_exact_partition_of_unity():
    t_grid = np.linspace(0.05, 35.0, 500)
    total = np.zeros_like(t_grid)
    for k in DEFAULT_KEY_RATE_TENORS:
        w = key_rate_tent_weight(t_grid, k, DEFAULT_KEY_RATE_TENORS)
        assert np.all(w >= -1e-15)
        assert np.all(w <= 1.0 + 1e-15)
        total += w
    np.testing.assert_allclose(total, np.ones_like(t_grid), atol=1e-14)

    for ki in DEFAULT_KEY_RATE_TENORS:
        for kj in DEFAULT_KEY_RATE_TENORS:
            expected = 1.0 if ki == kj else 0.0
            assert float(key_rate_tent_weight(ki, kj, DEFAULT_KEY_RATE_TENORS)) == pytest.approx(expected)


def test_key_rate_par_shifts_sum_exactly_to_parallel_shift(sample_curve: TreasuryYieldCurve):
    shift_bps = 1.0
    parallel = sample_curve.parallel_shift(shift_bps)
    kr_deltas = np.zeros_like(sample_curve._grid_par_yields)
    for kt in DEFAULT_KEY_RATE_TENORS:
        shifted = sample_curve.key_rate_shift(kt, shift_bps)
        kr_deltas += shifted._grid_par_yields - sample_curve._grid_par_yields

    parallel_delta = parallel._grid_par_yields - sample_curve._grid_par_yields
    np.testing.assert_allclose(kr_deltas, parallel_delta, atol=1e-15)
