"""Tests for credit_pricer day-count conventions, coupon schedules, and accrued interest."""

from datetime import date
import pytest

from credit_pricer.conventions import (
    DayCountConvention,
    accrued_interest,
    cashflow_times_in_years,
    generate_coupon_schedule,
    year_fraction,
)


def test_thirty_360_us_standard_periods():
    assert year_fraction(date(2025, 1, 15), date(2025, 7, 15), DayCountConvention.THIRTY_360_US) == pytest.approx(0.5)
    assert year_fraction(date(2025, 1, 1), date(2026, 1, 1), DayCountConvention.THIRTY_360_US) == pytest.approx(1.0)
    assert year_fraction(date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_360_US) == pytest.approx(60 / 360)
    assert year_fraction(date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_360_US) == pytest.approx(30 / 360)


def test_act_day_counts():
    d1, d2 = date(2025, 3, 15), date(2025, 9, 15)
    actual_days = (d2 - d1).days
    assert year_fraction(d1, d2, DayCountConvention.ACT_365) == pytest.approx(actual_days / 365.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(actual_days / 360.0)
    assert year_fraction(
        d1, d2, DayCountConvention.ACT_ACT_ICMA, freq=2, period_start=d1, period_end=d2
    ) == pytest.approx(0.5)


def test_coupon_schedule_backward_roll():
    sched = generate_coupon_schedule(date(2025, 3, 15), date(2027, 3, 15), freq=2)
    assert sched.prev_coupon_date == date(2025, 3, 15)
    assert sched.payment_dates == [
        date(2025, 9, 15),
        date(2026, 3, 15),
        date(2026, 9, 15),
        date(2027, 3, 15),
    ]
    times = cashflow_times_in_years(date(2025, 3, 15), sched)
    assert times == pytest.approx([0.5, 1.0, 1.5, 2.0])


def test_accrued_interest_on_and_between_coupons():
    ai_on = accrued_interest(date(2025, 3, 15), date(2030, 3, 15), coupon_rate=0.06, freq=2)
    assert ai_on == pytest.approx(0.0)

    ai_mid = accrued_interest(date(2025, 6, 15), date(2030, 3, 15), coupon_rate=0.06, freq=2)
    assert ai_mid == pytest.approx(1.50)

    ai_zero = accrued_interest(date(2025, 6, 15), date(2030, 3, 15), coupon_rate=0.0, freq=2)
    assert ai_zero == 0.0
