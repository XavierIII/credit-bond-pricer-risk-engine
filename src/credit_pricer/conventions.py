"""Day-count conventions, coupon schedule generation, and accrued interest calculations."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import List


class DayCountConvention(str, Enum):
    """Supported institutional fixed-income day-count conventions."""

    THIRTY_360_US = "30/360"
    ACT_ACT_ICMA = "ACT/ACT"
    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"


def _is_end_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def add_months(start: date, months: int, eom_rule: bool = False) -> date:
    """Shift a date by an integer number of months, preserving end-of-month if requested."""
    total_months = (start.year * 12 + (start.month - 1)) + months
    year, zero_month = divmod(total_months, 12)
    month = zero_month + 1
    last_day = calendar.monthrange(year, month)[1]
    if eom_rule:
        day = last_day
    else:
        day = min(start.day, last_day)
    return date(year, month, day)


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention = DayCountConvention.THIRTY_360_US,
    *,
    freq: int = 2,
    period_start: date | None = None,
    period_end: date | None = None,
) -> float:
    """Compute the year fraction between ``start`` and ``end`` under ``convention``.

    Parameters
    ----------
    start, end:
        Accrual start and end dates (``end >= start``).
    convention:
        Day-count convention (``30/360`` NASD/US Bond Basis, ``ACT/ACT`` ICMA,
        ``ACT/365`` Fixed, or ``ACT/360``).
    freq:
        Coupon frequency per year (used by ACT/ACT ICMA).
    period_start, period_end:
        Enclosing regular coupon period dates for ACT/ACT ICMA accrual fractions.
    """
    if end < start:
        raise ValueError(f"end date ({end}) must be >= start date ({start})")
    if end == start:
        return 0.0

    if convention == DayCountConvention.THIRTY_360_US:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year

        # US 30/360 (NASD / Bond Basis)
        if _is_end_of_feb(start) and _is_end_of_feb(end):
            d2 = 30
        if _is_end_of_feb(start):
            d1 = 30
        if d2 == 31 and d1 in (30, 31):
            d2 = 30
        if d1 == 31:
            d1 = 30

        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return days / 360.0

    actual_days = (end - start).days

    if convention == DayCountConvention.ACT_365:
        return actual_days / 365.0

    if convention == DayCountConvention.ACT_360:
        return actual_days / 360.0

    if convention == DayCountConvention.ACT_ACT_ICMA:
        if period_start is not None and period_end is not None:
            period_days = (period_end - period_start).days
            if period_days <= 0:
                raise ValueError("period_end must be strictly after period_start")
            return actual_days / (freq * period_days)
        # Fallback to ACT/ACT ISDA split across calendar years when no coupon period is supplied
        if start.year == end.year:
            denom = 366.0 if calendar.isleap(start.year) else 365.0
            return actual_days / denom
        y1_end = date(start.year + 1, 1, 1)
        y2_start = date(end.year, 1, 1)
        d1_denom = 366.0 if calendar.isleap(start.year) else 365.0
        d2_denom = 366.0 if calendar.isleap(end.year) else 365.0
        full_years = end.year - start.year - 1
        return (
            (y1_end - start).days / d1_denom
            + full_years
            + (end - y2_start).days / d2_denom
        )

    raise ValueError(f"Unsupported day-count convention: {convention}")


@dataclass(frozen=True)
class CouponSchedule:
    """Backward-rolled regular coupon schedule for a fixed-rate bond."""

    prev_coupon_date: date
    payment_dates: List[date]
    freq: int


def generate_coupon_schedule(
    settlement_date: date,
    maturity_date: date,
    freq: int = 2,
) -> CouponSchedule:
    """Generate backward-rolled coupon payment dates strictly after ``settlement_date``.

    Also returns ``prev_coupon_date`` (the coupon date on or immediately before
    ``settlement_date``) for exact accrued interest and fractional-period discounting.
    """
    if maturity_date <= settlement_date:
        raise ValueError(
            f"maturity_date ({maturity_date}) must be after settlement_date ({settlement_date})"
        )
    if freq not in (1, 2, 4, 12):
        raise ValueError(f"Unsupported coupon frequency: {freq}. Expected 1, 2, 4, or 12.")

    months_step = 12 // freq
    is_eom = maturity_date.day == calendar.monthrange(maturity_date.year, maturity_date.month)[1]

    future_dates: List[date] = []
    step = 0
    while True:
        candidate = add_months(maturity_date, -step * months_step, eom_rule=is_eom)
        if candidate <= settlement_date:
            prev_coupon = candidate
            break
        future_dates.append(candidate)
        step += 1

    future_dates.reverse()
    return CouponSchedule(
        prev_coupon_date=prev_coupon,
        payment_dates=future_dates,
        freq=freq,
    )


def accrued_interest(
    settlement_date: date,
    maturity_date: date,
    coupon_rate: float,
    freq: int = 2,
    convention: DayCountConvention = DayCountConvention.THIRTY_360_US,
    face_value: float = 100.0,
) -> float:
    """Calculate accrued interest per ``face_value`` (default 100 par)."""
    if coupon_rate == 0.0:
        return 0.0

    schedule = generate_coupon_schedule(settlement_date, maturity_date, freq=freq)
    prev_cpn = schedule.prev_coupon_date
    next_cpn = schedule.payment_dates[0]

    if settlement_date == prev_cpn:
        return 0.0

    if convention == DayCountConvention.ACT_ACT_ICMA:
        accrual_frac = (settlement_date - prev_cpn).days / (next_cpn - prev_cpn).days
        return face_value * (coupon_rate / freq) * accrual_frac

    yf = year_fraction(
        prev_cpn,
        settlement_date,
        convention=convention,
        freq=freq,
        period_start=prev_cpn,
        period_end=next_cpn,
    )
    return face_value * coupon_rate * yf


def cashflow_times_in_years(
    settlement_date: date,
    schedule: CouponSchedule,
    convention: DayCountConvention = DayCountConvention.THIRTY_360_US,
) -> List[float]:
    """Compute exact time-to-payment (in years) for each future cashflow date.

    Uses standard street fractional-period counting relative to the enclosing
    coupon period so that on a coupon date times are exact multiples of ``1/freq``,
    and between coupon dates the fractional first period matches the day-count basis.
    """
    prev_cpn = schedule.prev_coupon_date
    next_cpn = schedule.payment_dates[0]
    freq = schedule.freq

    if settlement_date == prev_cpn:
        w = 1.0
    elif convention == DayCountConvention.ACT_ACT_ICMA:
        period_days = (next_cpn - prev_cpn).days
        remaining_days = (next_cpn - settlement_date).days
        w = remaining_days / period_days
    else:
        period_yf = year_fraction(prev_cpn, next_cpn, convention=convention, freq=freq)
        rem_yf = year_fraction(settlement_date, next_cpn, convention=convention, freq=freq)
        w = rem_yf / period_yf if period_yf > 0 else 1.0

    return [(w + i) / freq for i in range(len(schedule.payment_dates))]
