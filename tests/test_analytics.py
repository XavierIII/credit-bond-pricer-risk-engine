"""Tests for bond pricing, YTM, G-spread, Z-spread, duration, convexity, DV01, CS01, and KRDV01."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from credit_risk_engine.analytics import (
    analyze_bond,
    clean_price_from_ytm,
    cs01,
    dirty_price_from_ytm,
    dirty_price_from_z_spread,
    duration_and_convexity,
    g_spread,
    yield_dv01,
    yield_to_maturity,
    z_spread,
)
from credit_risk_engine.bond import FixedRateBond, make_par_treasury
from credit_risk_engine.conventions import DayCountConvention
from credit_risk_engine.curves import DEFAULT_KEY_TENORS, TreasuryCurve


@pytest.fixture
def ust_curve() -> TreasuryCurve:
    return TreasuryCurve.from_par_dict(
        as_of_date=date(2026, 12, 30),
        par_yields_by_tenor={
            1.0 / 12.0: 0.0430,
            0.25: 0.0426,
            0.5: 0.0422,
            1.0: 0.0418,
            2.0: 0.0415,
            3.0: 0.0418,
            5.0: 0.0426,
            7.0: 0.0436,
            10.0: 0.0447,
            20.0: 0.0471,
            30.0: 0.0475,
        },
        source="test",
    )


def test_par_bond_ytm_equals_coupon_on_coupon_date() -> None:
    settle = date(2026, 5, 15)
    bond = FixedRateBond(
        bond_id="PAR 5.50 05/36",
        issuer="Test IG",
        coupon_rate=0.055,
        maturity_date=date(2036, 5, 15),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    ytm = yield_to_maturity(bond, clean_price=100.0, settlement_date=settle)
    assert ytm == pytest.approx(0.055, abs=1e-11)
    assert clean_price_from_ytm(bond, ytm, settle) == pytest.approx(100.0, abs=1e-10)


def test_par_treasury_has_zero_z_spread_and_zero_g_spread(ust_curve: TreasuryCurve) -> None:
    settle = ust_curve.as_of_date
    for tenor in (2.0, 5.0, 10.0, 30.0):
        par_y = float(ust_curve.par_yield(tenor))
        ust = make_par_treasury(tenor, par_y, settle)
        ba = analyze_bond(ust, ust_curve, settlement_date=settle, clean_price=100.0)
        assert ba.ytm == pytest.approx(par_y, abs=1e-10)
        assert ba.g_spread_bps == pytest.approx(0.0, abs=1e-4)
        assert ba.z_spread_bps == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("compounding", ["annual", "semiannual"])
def test_z_spread_exact_formula_repricing(
    ust_curve: TreasuryCurve, compounding: str
) -> None:
    """Verify exact Z-spread repricing: P = sum_t CF_t / (1 + r_t + z)^t."""
    settle = ust_curve.as_of_date
    bond = FixedRateBond(
        bond_id="VZ 5.45 08/36",
        issuer="Verizon",
        coupon_rate=0.0545,
        maturity_date=date(2036, 8, 15),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    clean_p = 97.80
    sched = bond.cashflow_schedule(settle)
    target_dirty = clean_p + sched.accrued_interest

    z = z_spread(bond, clean_p, ust_curve, settle, compounding=compounding)  # type: ignore[arg-type]
    repriced = dirty_price_from_z_spread(
        bond, z, ust_curve, settle, compounding=compounding  # type: ignore[arg-type]
    )
    assert repriced == pytest.approx(target_dirty, abs=1e-10)

    # Directly verify literal annual equation P = sum_t CF_t / (1 + r_t + z)^t
    if compounding == "annual":
        r_t = np.asarray(ust_curve.spot_rate(sched.times, compounding="annual"))
        literal_price = float(np.sum(sched.cashflows / ((1.0 + r_t + z) ** sched.times)))
        assert literal_price == pytest.approx(target_dirty, abs=1e-10)


def test_analytical_duration_convexity_match_finite_differences() -> None:
    settle = date(2026, 12, 30)
    bond = FixedRateBond(
        bond_id="IG 5.25 09/35",
        issuer="IG Corp",
        coupon_rate=0.0525,
        maturity_date=date(2035, 9, 15),
        frequency=2,
    )
    ytm = 0.0585
    p0 = dirty_price_from_ytm(bond, ytm, settle)
    _, mod_dur, conv = duration_and_convexity(bond, ytm, settle)

    dy = 1e-5
    p_up = dirty_price_from_ytm(bond, ytm + dy, settle)
    p_dn = dirty_price_from_ytm(bond, ytm - dy, settle)

    fd_mod_dur = -(p_up - p_dn) / (2.0 * dy * p0)
    fd_conv = (p_up - 2.0 * p0 + p_dn) / (dy**2 * p0)

    assert mod_dur == pytest.approx(fd_mod_dur, rel=1e-6)
    assert conv == pytest.approx(fd_conv, rel=1e-5)

    # DV01 matches P * ModDur * 1e-4
    dv01_val = yield_dv01(bond, ytm, settle)
    assert dv01_val == pytest.approx(p0 * mod_dur * 1e-4, rel=1e-6)


def test_zero_coupon_bond_closed_form_identities() -> None:
    settle = date(2026, 12, 30)
    zc = FixedRateBond(
        bond_id="ZERO 0.00 12/36",
        issuer="Zero Corp",
        coupon_rate=0.0,
        maturity_date=date(2036, 12, 30),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT,
    )
    ytm = 0.06
    mac_dur, mod_dur, conv = duration_and_convexity(zc, ytm, settle)
    # 10Y zero-coupon bond: MacDur == 10.0, ModDur == 10 / (1 + y/2), Conv == 10 * 10.5 / (1 + y/2)^2
    assert mac_dur == pytest.approx(10.0, abs=1e-10)
    assert mod_dur == pytest.approx(10.0 / 1.03, abs=1e-10)
    assert conv == pytest.approx(10.0 * 10.5 / (1.03**2), abs=1e-10)


def test_distressed_hy_bond_and_krdv01_reconciliation(ust_curve: TreasuryCurve) -> None:
    settle = ust_curve.as_of_date
    hy_bond = FixedRateBond(
        bond_id="DISTRESSED 8.50 07/31",
        issuer="HY Issuer",
        coupon_rate=0.085,
        maturity_date=date(2031, 7, 15),
        rating="CCC+",
        sector="Telecom",
    )
    ba = analyze_bond(hy_bond, ust_curve, settlement_date=settle, clean_price=62.50)
    assert ba.ytm > 0.20  # Deeply distressed yield > 20%
    assert ba.g_spread_bps > 1500.0
    assert ba.z_spread_bps > 1500.0
    assert ba.cs01_per_100 > 0.0
    assert ba.dv01_per_100 > 0.0

    # Sum of KRDV01 across [2Y, 5Y, 10Y, 30Y] must reconcile tightly to Parallel Curve DV01
    kr_sum = sum(ba.krdv01_per_100[k] for k in DEFAULT_KEY_TENORS)
    assert kr_sum == pytest.approx(ba.curve_dv01_per_100, rel=1e-3)


def test_g_spread_and_cs01_signs(ust_curve: TreasuryCurve) -> None:
    settle = ust_curve.as_of_date
    bond = FixedRateBond(
        bond_id="IG 5.00 12/31",
        issuer="IG Co",
        coupon_rate=0.05,
        maturity_date=date(2031, 12, 30),
        rating="A",
    )
    ytm = 0.0526
    gs = g_spread(bond, ytm, ust_curve, settle)
    # 5Y par yield is 4.26%, so G-spread is ~100 bps
    assert gs * 10_000.0 == pytest.approx(100.0, abs=0.5)

    ba = analyze_bond(bond, ust_curve, settlement_date=settle, ytm=ytm)
    bond_cs01 = cs01(bond, ba.z_spread, ust_curve, settle)
    assert bond_cs01 == pytest.approx(ba.cs01_per_100, abs=1e-12)
    assert bond_cs01 > 0.0
