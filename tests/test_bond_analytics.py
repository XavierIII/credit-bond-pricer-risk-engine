"""Tests for single-bond YTM, G-Spread, Z-Spread, Duration, Convexity, DV01, CS01, and KRDV01."""

from datetime import date
import numpy as np
import pytest

from credit_pricer.analytics import (
    analyze_bond,
    duration_and_convexity,
    price_from_yield,
    price_from_z_spread,
    solve_ytm,
)
from credit_pricer.bond import CorporateBond
from credit_pricer.curve import DEFAULT_KEY_RATE_TENORS, TreasuryYieldCurve
from credit_pricer.fred_client import default_offline_par_curve


@pytest.fixture
def curve() -> TreasuryYieldCurve:
    return TreasuryYieldCurve.from_snapshot(default_offline_par_curve())


def test_par_bond_ytm_equals_coupon_on_coupon_date(curve: TreasuryYieldCurve):
    settle = date(2025, 3, 15)
    bond = CorporateBond(
        bond_id="PAR_5Y",
        issuer="Test Corp",
        coupon_rate=0.055,
        maturity_date=date(2030, 3, 15),
        market_clean_price=100.0,
    )
    res = analyze_bond(bond, curve, settlement_date=settle)
    assert res.accrued_interest == pytest.approx(0.0)
    assert res.ytm == pytest.approx(0.055, abs=1e-12)


def test_zero_coupon_bond_closed_form_duration_and_convexity():
    T = 10.0
    y = 0.06
    m = 2
    times = np.array([T])
    amounts = np.array([100.0])

    dirty_px = price_from_yield(times, amounts, y, freq=m)
    assert solve_ytm(times, amounts, dirty_px, freq=m) == pytest.approx(y, abs=1e-12)

    mac_d, mod_d, conv = duration_and_convexity(times, amounts, y, freq=m)
    assert mac_d == pytest.approx(T, abs=1e-12)
    assert mod_d == pytest.approx(T / (1.0 + y / m), abs=1e-12)
    assert conv == pytest.approx(T * (T + 1.0 / m) / ((1.0 + y / m) ** 2), abs=1e-12)


def test_par_treasury_has_zero_g_spread_and_zero_z_spread(curve: TreasuryYieldCurve):
    settle = date(2025, 3, 15)
    par_10y = float(curve.par_yield(10.0, method="linear"))
    tsy_like = CorporateBond(
        bond_id="UST_10Y_PAR",
        issuer="US Treasury",
        rating="UST",
        coupon_rate=par_10y,
        maturity_date=date(2035, 3, 15),
        market_clean_price=100.0,
    )
    res = analyze_bond(tsy_like, curve, settlement_date=settle, z_compounding="semi_annual")
    assert res.g_spread_bps == pytest.approx(0.0, abs=1e-7)
    assert res.z_spread_bps == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("compounding", ["semi_annual", "annual"])
def test_z_spread_round_trip_exactness(curve: TreasuryYieldCurve, compounding: str):
    settle = date(2025, 3, 14)
    bond = CorporateBond(
        bond_id="CORP_HY_8Y",
        issuer="HighYield Co",
        rating="BB-",
        coupon_rate=0.0775,
        maturity_date=date(2033, 6, 15),
        market_clean_price=98.42,
    )
    res = analyze_bond(bond, curve, settlement_date=settle, z_compounding=compounding)  # type: ignore[arg-type]

    _, times, amounts = bond.cashflows(settle)
    repriced = price_from_z_spread(
        times,
        amounts,
        curve,
        res.z_spread_bps * 1e-4,
        freq=bond.freq,
        compounding=compounding,  # type: ignore[arg-type]
    )
    assert repriced == pytest.approx(res.dirty_price, abs=1e-9)

    # Literal prompt equation check for annual compounding: P = sum_t CF_t / (1 + r_t + z)^t
    if compounding == "annual":
        r_ann = np.asarray(curve.zero_rate(times, compounding="annual"), dtype=float)
        manual_px = float(np.sum(amounts / ((1.0 + r_ann + res.z_spread_bps * 1e-4) ** times)))
        assert manual_px == pytest.approx(res.dirty_price, abs=1e-9)

    bond_by_z = CorporateBond(
        bond_id="CORP_HY_8Y_Z",
        issuer="HighYield Co",
        rating="BB-",
        coupon_rate=0.0775,
        maturity_date=date(2033, 6, 15),
        quoted_z_spread_bps=res.z_spread_bps,
    )
    res_z = analyze_bond(bond_by_z, curve, settlement_date=settle, z_compounding=compounding)  # type: ignore[arg-type]
    assert res_z.clean_price == pytest.approx(98.42, abs=1e-8)
    assert res_z.ytm == pytest.approx(res.ytm, abs=1e-10)


def test_analytical_duration_convexity_match_finite_differences(curve: TreasuryYieldCurve):
    settle = date(2025, 3, 14)
    bond = CorporateBond(
        bond_id="IG_10Y",
        issuer="Bank Corp",
        rating="A-",
        coupon_rate=0.054,
        maturity_date=date(2035, 5, 15),
        market_clean_price=99.25,
    )
    res = analyze_bond(bond, curve, settlement_date=settle)
    _, times, amounts = bond.cashflows(settle)

    dy = 1e-4
    p0 = res.dirty_price
    p_up = price_from_yield(times, amounts, res.ytm + dy, freq=bond.freq)
    p_dn = price_from_yield(times, amounts, res.ytm - dy, freq=bond.freq)

    fd_mod_dur = -(p_up - p_dn) / (2.0 * dy * p0)
    fd_conv = (p_up + p_dn - 2.0 * p0) / ((dy**2) * p0)
    fd_dv01 = (p_dn - p_up) / 2.0

    assert res.modified_duration == pytest.approx(fd_mod_dur, rel=1e-5)
    assert res.convexity == pytest.approx(fd_conv, rel=1e-3)
    assert res.yield_dv01_per_100 == pytest.approx(fd_dv01, rel=1e-5)


def test_key_rate_dv01_sums_to_parallel_curve_dv01(curve: TreasuryYieldCurve):
    settle = date(2025, 3, 14)
    bond = CorporateBond(
        bond_id="IG_15Y",
        issuer="Industrial Co",
        rating="BBB+",
        coupon_rate=0.058,
        maturity_date=date(2040, 8, 15),
        market_clean_price=97.60,
    )
    res = analyze_bond(bond, curve, settlement_date=settle)
    kr_sum = sum(res.key_rate_dv01_per_100[k] for k in DEFAULT_KEY_RATE_TENORS)
    assert kr_sum == pytest.approx(res.curve_dv01_per_100, rel=5e-4)
    assert res.key_rate_dv01_per_100[10.0] > 0.0
    assert res.key_rate_dv01_per_100[30.0] > 0.0


def test_ig_vs_hy_spread_and_cs01_behavior(curve: TreasuryYieldCurve):
    settle = date(2025, 3, 14)
    ig = CorporateBond(
        bond_id="IG_7Y",
        issuer="Prime Tech",
        rating="AA",
        coupon_rate=0.05,
        maturity_date=date(2032, 3, 15),
        quoted_z_spread_bps=65.0,
    )
    hy = CorporateBond(
        bond_id="HY_7Y",
        issuer="Leveraged Co",
        rating="B+",
        coupon_rate=0.05,
        maturity_date=date(2032, 3, 15),
        quoted_z_spread_bps=420.0,
    )
    r_ig = analyze_bond(ig, curve, settlement_date=settle)
    r_hy = analyze_bond(hy, curve, settlement_date=settle)

    assert r_ig.credit_tier == "IG"
    assert r_hy.credit_tier == "HY"
    assert r_hy.clean_price < r_ig.clean_price
    assert r_hy.ytm > r_ig.ytm
    assert r_hy.g_spread_bps > r_ig.g_spread_bps
    assert r_hy.cs01_per_100 > 0.0
    assert r_ig.cs01_per_100 > r_hy.cs01_per_100
