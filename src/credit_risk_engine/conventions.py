"""Day-count conventions and date utilities for US Corporate and Treasury bonds."""

from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    THIRTY_360 = "30/360"  # US NASD / SIFMA corporate bond standard
    ACT_ACT = "ACT/ACT"  # ICMA bond basis (US Treasuries)
    ACT_360 = "ACT/360"  # Money market / short-end bills
    ACT_365 = "ACT/365"  # ACT/365 Fixed

    @classmethod
    def from_str(cls, value: str) -> DayCountConvention:
        normalized = value.strip().upper().replace("_", "/")
        aliases = {
            "30/360": cls.THIRTY_360,
            "30/360US": cls.THIRTY_360,
            "30U/360": cls.THIRTY_360,
            "ACT/ACT": cls.ACT_ACT,
            "ACTUAL/ACTUAL": cls.ACT_ACT,
            "ACT/ACT ICMA": cls.ACT_ACT,
            "ACT/360": cls.ACT_360,
            "ACTUAL/360": cls.ACT_360,
            "ACT/365": cls.ACT_365,
            "ACT/365F": cls.ACT_365,
            "ACTUAL/365": cls.ACT_365,
        }
        if normalized not in aliases:
            raise ValueError(f"Unsupported day-count convention: {value!r}")
        return aliases[normalized]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Shift a date by an integer number of months, optionally preserving EOM."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = calendar.monthrange(year, month)[1]
    if preserve_eom:
        day = last_day
    else:
        day = min(d.day, last_day)
    return date(year, month, day)


def days_30_360_us(start: date, end: date) -> int:
    """Compute day count under US 30/360 (NASD / SIFMA) rules."""
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day

    start_is_feb_eom = m1 == 2 and is_end_of_month(start)
    end_is_feb_eom = m2 == 2 and is_end_of_month(end)

    if start_is_feb_eom and end_is_feb_eom:
        d2 = 30
    if start_is_feb_eom:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention = DayCountConvention.THIRTY_360,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int = 2,
) -> float:
    """Compute the year fraction between `start` and `end`."""
    if end < start:
        return -year_fraction(end, start, convention, period_start, period_end, frequency)
    if end == start:
        return 0.0

    if convention == DayCountConvention.THIRTY_360:
        return days_30_360_us(start, end) / 360.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.ACT_365:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_ACT:
        if period_start is not None and period_end is not None and period_end > period_start:
            period_days = (period_end - period_start).days
            return ((end - start).days / period_days) / float(frequency)
        # Exact calendar-year split fallback (ACT/ACT ISDA)
        if start.year == end.year:
            days_in_year = 366.0 if calendar.isleap(start.year) else 365.0
            return (end - start).days / days_in_year
        total = 0.0
        cur = start
        while cur.year < end.year:
            year_end = date(cur.year + 1, 1, 1)
            days_in_year = 366.0 if calendar.isleap(cur.year) else 365.0
            total += (year_end - cur).days / days_in_year
            cur = year_end
        days_in_end = 366.0 if calendar.isleap(end.year) else 365.0
        total += (end - cur).days / days_in_end
        return total

    raise ValueError(f"Unhandled day-count convention: {convention}")


def accrual_period_fraction(
    prev_coupon: date,
    settlement_date: date,
    next_coupon: date,
    convention: DayCountConvention = DayCountConvention.THIRTY_360,
    frequency: int = 2,
) -> float:
    """Return the fraction of the current coupon period accrued as of `settlement_date`.

    Result lies in [0, 1). Used to compute accrued interest and the stub time
    to the next coupon payment under street-standard bond conventions.
    """
    if settlement_date <= prev_coupon:
        return 0.0
    if settlement_date >= next_coupon:
        return 1.0

    if convention == DayCountConvention.THIRTY_360:
        period_days = 360.0 / float(frequency)
        frac = days_30_360_us(prev_coupon, settlement_date) / period_days
        return float(min(max(frac, 0.0), 1.0))

    if convention == DayCountConvention.ACT_ACT:
        return (settlement_date - prev_coupon).days / float((next_coupon - prev_coupon).days)

    if convention == DayCountConvention.ACT_360:
        return (settlement_date - prev_coupon).days / (360.0 / float(frequency))

    if convention == DayCountConvention.ACT_365:
        return (settlement_date - prev_coupon).days / (365.0 / float(frequency))

    raise ValueError(f"Unhandled day-count convention: {convention}")
