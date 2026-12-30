"""Tests for day-count conventions, date rolling, and bond cashflow schedules."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from credit_risk_engine.bond import FixedRateBond, infer_credit_tier, make_par_treasury
from credit_risk_engine.conventions import (
    DayCountConvention,
    accrual_period_fraction,
    add_months,
    days_30_360_us,
    year_fraction,
)


def test_days_30_360_us_standard_and_eom_rules() -> None:
    # Exact 6-month corporate period = 180 days
    assert days_30_360_us(date(2026, 5, 15), date(2026, 11, 15)) == 180
    # Full year = 360 days
    assert days_30_360_us(date(2026, 1, 1), date(2027, 1, 1)) == 360
    # 31st day adjustment: Jan 31 to Mar 31 -> d1=30, d2=30 -> 60 days
    assert days_30_360_us(date(2026, 1, 31), date(2026, 3, 31)) == 60
    # Feb EOM to Feb EOM -> 360 days
    assert days_30_360_us(date(2024, 2, 29), date(2025, 2, 28)) == 360


def test_act_act_icma_and_accrual_fraction() -> None:
    prev_c = date(2026, 5, 15)
    next_c = date(2026, 11, 15)  # 184 actual days
    settle = date(2026, 8, 15)  # 92 actual days -> exactly 0.5 of period
    frac = accrual_period_fraction(prev_c, settle, next_c, DayCountConvention.ACT_ACT, frequency=2)
    assert frac == pytest.approx(92.0 / 184.0, abs=1e-12)
    yf = year_fraction(
        prev_c, settle, DayCountConvention.ACT_ACT, period_start=prev_c, period_end=next_c, frequency=2
    )
    assert yf == pytest.approx(0.25, abs=1e-12)


def test_add_months_preserves_end_of_month() -> None:
    # Feb 28 (non-leap) + 6 months with EOM -> Aug 31
    assert add_months(date(2026, 2, 28), 6, preserve_eom=True) == date(2026, 8, 31)
    # Aug 31 - 6 months with EOM -> Feb 28 (2026) or Feb 29 (2024)
    assert add_months(date(2026, 8, 31), -6, preserve_eom=True) == date(2026, 2, 28)
    assert add_months(date(2024, 8, 31), -6, preserve_eom=True) == date(2024, 2, 29)


def test_bond_schedule_on_coupon_date_has_zero_accrued() -> None:
    bond = FixedRateBond(
        bond_id="TEST 5.00 05/31",
        issuer="Test Corp",
        coupon_rate=0.05,
        maturity_date=date(2031, 5, 15),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    sched = bond.cashflow_schedule(date(2026, 5, 15))
    assert sched.accrued_fraction == pytest.approx(0.0, abs=1e-12)
    assert sched.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert len(sched.payment_dates) == 10
    np.testing.assert_allclose(sched.times, np.arange(1, 11) * 0.5, atol=1e-12)
    assert sched.cashflows[0] == pytest.approx(2.5)
    assert sched.cashflows[-1] == pytest.approx(102.5)


def test_bond_schedule_mid_period_accrued_30_360() -> None:
    bond = FixedRateBond(
        bond_id="CORP 6.00 11/30",
        issuer="Corp",
        coupon_rate=0.06,
        maturity_date=date(2030, 11, 15),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    # 90 days out of 180 -> 0.5 of $3 semi-annual coupon = $1.50 accrued
    sched = bond.cashflow_schedule(date(2026, 8, 15))
    assert sched.accrued_fraction == pytest.approx(0.5, abs=1e-12)
    assert sched.accrued_interest == pytest.approx(1.50, abs=1e-12)
    # First cashflow is 0.25Y away, then 0.75Y, 1.25Y, ...
    assert sched.times[0] == pytest.approx(0.25, abs=1e-12)
    assert sched.times[1] == pytest.approx(0.75, abs=1e-12)


def test_matured_bond_raises() -> None:
    bond = FixedRateBond(
        bond_id="OLD",
        issuer="Old",
        coupon_rate=0.05,
        maturity_date=date(2026, 1, 15),
    )
    with pytest.raises(ValueError, match="matured"):
        bond.cashflow_schedule(date(2026, 1, 15))


def test_credit_tier_inference_and_par_treasury_helper() -> None:
    assert infer_credit_tier("AA+") == "IG"
    assert infer_credit_tier("BBB-") == "IG"
    assert infer_credit_tier("BB+") == "HY"
    assert infer_credit_tier("CCC") == "HY"
    assert infer_credit_tier("UST") == "UST"

    ust10 = make_par_treasury(10.0, 0.0445, date(2026, 12, 30))
    assert ust10.credit_tier == "UST"
    assert ust10.day_count == DayCountConvention.ACT_ACT
    assert ust10.maturity_date == date(2036, 12, 30)
