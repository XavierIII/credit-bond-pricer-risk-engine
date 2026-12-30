"""Fixed-rate IG/HY corporate bond and benchmark US Treasury instrument models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Optional, Tuple

import numpy as np

from credit_pricer.conventions import (
    CouponSchedule,
    DayCountConvention,
    accrued_interest,
    cashflow_times_in_years,
    generate_coupon_schedule,
)

CreditTier = Literal["IG", "HY", "GOVT"]


def infer_credit_tier(rating: str) -> CreditTier:
    """Classify an S&P/Fitch-style credit rating into IG, HY, or GOVT."""
    cleaned = rating.strip().upper()
    if cleaned in ("UST", "GOVT", "TSY", "SOV"):
        return "GOVT"
    if cleaned.startswith(("AAA", "AA", "BBB")):
        return "IG"
    if cleaned.startswith("A") and not cleaned.startswith(("AA", "AAA")):
        return "IG"
    return "HY"


@dataclass(frozen=True)
class CorporateBond:
    """Fixed-rate Investment-Grade or High-Yield corporate bond specification."""

    bond_id: str
    issuer: str
    coupon_rate: float  # annual decimal, e.g. 0.0525 for 5.25%
    maturity_date: date
    rating: str = "BBB"
    sector: str = "Corporate"
    credit_tier: Optional[CreditTier] = None
    freq: int = 2
    day_count: DayCountConvention = DayCountConvention.THIRTY_360_US
    face_value: float = 100.0
    market_clean_price: Optional[float] = None
    quoted_z_spread_bps: Optional[float] = None

    def __post_init__(self) -> None:
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate must be non-negative")
        if self.freq not in (1, 2, 4, 12):
            raise ValueError("freq must be one of 1, 2, 4, 12")
        if self.face_value <= 0:
            raise ValueError("face_value must be strictly positive")
        if self.credit_tier is None:
            object.__setattr__(self, "credit_tier", infer_credit_tier(self.rating))

    def schedule(self, settlement_date: date) -> CouponSchedule:
        """Return the backward-rolled future coupon schedule."""
        return generate_coupon_schedule(settlement_date, self.maturity_date, freq=self.freq)

    def accrued_interest(self, settlement_date: date) -> float:
        """Return accrued interest per ``face_value`` (default 100 par)."""
        return accrued_interest(
            settlement_date=settlement_date,
            maturity_date=self.maturity_date,
            coupon_rate=self.coupon_rate,
            freq=self.freq,
            convention=self.day_count,
            face_value=self.face_value,
        )

    def cashflows(
        self, settlement_date: date
    ) -> Tuple[list[date], np.ndarray, np.ndarray]:
        """Return ``(payment_dates, times_years, amounts)`` per ``face_value``."""
        sched = self.schedule(settlement_date)
        times = np.asarray(
            cashflow_times_in_years(settlement_date, sched, convention=self.day_count),
            dtype=float,
        )
        n = len(sched.payment_dates)
        cpn = self.face_value * self.coupon_rate / self.freq
        amounts = np.full(n, cpn, dtype=float)
        amounts[-1] += self.face_value
        return sched.payment_dates, times, amounts


@dataclass(frozen=True)
class ParTreasuryInstrument:
    """Synthetic On-The-Run (OTR) Par US Treasury hedge instrument (2Y, 5Y, 10Y, 30Y)."""

    tenor_years: float
    coupon_rate: float
    freq: int = 2
    face_value: float = 100.0

    @property
    def label(self) -> str:
        return f"UST {self.tenor_years:g}Y"

    def cashflows(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(times_years, amounts_per_100)`` for the par Treasury."""
        n_periods = int(round(self.tenor_years * self.freq))
        if n_periods <= 0:
            raise ValueError("tenor_years must produce at least one payment period.")
        times = np.arange(1, n_periods + 1, dtype=float) / self.freq
        cpn = self.face_value * self.coupon_rate / self.freq
        amounts = np.full(n_periods, cpn, dtype=float)
        amounts[-1] += self.face_value
        return times, amounts
