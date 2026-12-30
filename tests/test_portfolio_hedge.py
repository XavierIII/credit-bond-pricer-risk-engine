"""Tests for portfolio risk aggregation and exact US Treasury key-rate hedging."""

from datetime import date
from pathlib import Path
import numpy as np
import pytest

from credit_pricer.bond import CorporateBond
from credit_pricer.curve import DEFAULT_KEY_RATE_TENORS, TreasuryYieldCurve
from credit_pricer.fred_client import default_offline_par_curve
from credit_pricer.portfolio import (
    PortfolioPosition,
    analyze_portfolio,
    load_portfolio_csv,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def curve() -> TreasuryYieldCurve:
    return TreasuryYieldCurve.from_snapshot(default_offline_par_curve())


@pytest.fixture
def sample_positions() -> list[PortfolioPosition]:
    return load_portfolio_csv(DATA_DIR / "sample_portfolio.csv")


def test_portfolio_exact_treasury_hedge_zeroes_all_key_rate_buckets(
    sample_positions: list[PortfolioPosition], curve: TreasuryYieldCurve
):
    report = analyze_portfolio(sample_positions, curve, settlement_date=curve.as_of_date)

    assert report.sum_bucket_dv01 == pytest.approx(report.total_curve_dv01, rel=5e-4)

    for alloc in report.hedge_allocations:
        assert alloc.post_hedge_residual_dv01 == pytest.approx(0.0, abs=1e-9)
        assert alloc.exact_hedge_notional < 0.0

    assert abs(report.post_hedge_parallel_dv01) < 0.001 * abs(report.total_curve_dv01)

    tier_df = report.tier_breakdown_dataframe()
    assert set(tier_df["tier"]) == {"IG", "HY"}
    assert tier_df["notional"].sum() == pytest.approx(report.total_notional)
    assert tier_df["total_dv01"].sum() == pytest.approx(report.total_curve_dv01)
    assert tier_df["total_cs01"].sum() == pytest.approx(report.total_cs01)


def test_nonlinear_stress_scenarios_confirm_high_hedge_effectiveness(
    sample_positions: list[PortfolioPosition], curve: TreasuryYieldCurve
):
    report = analyze_portfolio(sample_positions, curve, settlement_date=curve.as_of_date)
    by_name = {s.scenario_name: s for s in report.stress_scenarios}

    assert by_name["Parallel +1bp UST"].hedge_effectiveness_pct > 99.9

    for scen in report.stress_scenarios:
        assert scen.hedge_effectiveness_pct > 97.0, (
            f"Low hedge effectiveness ({scen.hedge_effectiveness_pct:.2f}%) "
            f"on {scen.scenario_name}"
        )


def test_short_credit_position_requires_long_treasury_hedge(curve: TreasuryYieldCurve):
    bond = CorporateBond(
        bond_id="SHORT_10Y",
        issuer="Short Corp",
        rating="BBB",
        coupon_rate=0.055,
        maturity_date=date(2035, 3, 15),
        market_clean_price=100.0,
    )
    report = analyze_portfolio(
        [PortfolioPosition(bond=bond, notional=-10_000_000.0)],
        curve,
        settlement_date=date(2025, 3, 14),
    )
    assert report.total_curve_dv01 < 0.0
    assert report.total_cs01 < 0.0
    hedge_10y = next(h for h in report.hedge_allocations if h.tenor_years == 10.0)
    assert hedge_10y.exact_hedge_notional > 0.0
    for h in report.hedge_allocations:
        assert h.post_hedge_residual_dv01 == pytest.approx(0.0, abs=1e-9)


def test_hedge_matrix_is_well_conditioned(
    sample_positions: list[PortfolioPosition], curve: TreasuryYieldCurve
):
    report = analyze_portfolio(sample_positions, curve)
    cond = float(np.linalg.cond(report.hedge_matrix))
    assert cond < 100.0
    assert report.hedge_matrix.shape == (len(DEFAULT_KEY_RATE_TENORS), len(DEFAULT_KEY_RATE_TENORS))
