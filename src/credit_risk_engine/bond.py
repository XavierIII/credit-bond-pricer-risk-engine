"""Fixed-rate bond instrument models and cashflow schedule generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np

from credit_risk_engine.conventions import (
    DayCountConvention,
    accrual_period_fraction,
    add_months,
    is_end_of_month,
    year_fraction,
)

CreditTier = Literal["IG", "HY", "UST"]

IG_RATINGS = {
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "Aaa",
    "Aa1",
    "Aa2",
    "Aa3",
    "A1",
    "A2",
    "A3",
    "Baa1",
    "Baa2",
    "Baa3",
}


def infer_credit_tier(rating: str) -> CreditTier:
    """Classify an S&P/Moody's rating string into IG, HY, or UST."""
    cleaned = rating.strip()
    if cleaned.upper() in {"UST", "GOV", "SOV", "TSY"}:
        return "UST"
    if cleaned in IG_RATINGS or cleaned.upper() in {r.upper() for r in IG_RATINGS}:
        return "IG"
    return "HY"


@dataclass(frozen=True)
class CashflowSchedule:
    """Concrete future cashflows of a bond from a given settlement date."""

    settlement_date: date
    previous_coupon_date: date
    payment_dates: tuple[date, ...]
    times: np.ndarray  # Time to cashflow in years (street period-fraction convention)
    cashflows: np.ndarray  # Cashflow amounts per `face_value` (default 100.0)
    accrued_fraction: float  # Fraction of current coupon period elapsed [0, 1)
    accrued_interest: float  # Accrued interest per `face_value`
    time_to_maturity: float  # Exact time to maturity in years


@dataclass(frozen=True)
class FixedRateBond:
    """Fixed-rate bullet bond (IG/HY corporate or US Treasury benchmark).

    Parameters
    ----------
    bond_id:
        Unique identifier (e.g., CUSIP, ISIN, or desk ticker such as `AAPL 4.65 02/36`).
    issuer:
        Legal issuer or ticker name.
    coupon_rate:
        Annual coupon rate as a decimal (e.g., `0.055` for 5.50%).
    maturity_date:
        Final maturity date.
    issue_date:
        Optional issue/dated date. If omitted, coupon dates roll backward from maturity.
    frequency:
        Coupon payments per year (`2` for semi-annual USD corporates & Treasuries).
    face_value:
        Par face value for price quoting (default `100.0`).
    day_count:
        Day-count convention (`30/360` for USD corporate bonds, `ACT/ACT` for US Treasuries).
    rating:
        Credit rating (e.g., `A+`, `BBB`, `BB-`, `B`, `UST`).
    credit_tier:
        Optional explicit tier (`"IG"`, `"HY"`, `"UST"`). Inferred from `rating` if omitted.
    sector:
        Industry sector (e.g., `Technology`, `Financials`, `Energy`, `US Treasury`).
    """

    bond_id: str
    issuer: str
    coupon_rate: float
    maturity_date: date
    issue_date: date | None = None
    frequency: int = 2
    face_value: float = 100.0
    day_count: DayCountConvention = DayCountConvention.THIRTY_360
    rating: str = "BBB"
    credit_tier: CreditTier | None = None
    sector: str = "Corporate"

    def __post_init__(self) -> None:
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError(f"frequency must be one of (1, 2, 4, 12), got {self.frequency}")
        if self.coupon_rate < 0.0:
            raise ValueError(f"coupon_rate must be non-negative, got {self.coupon_rate}")
        if self.face_value <= 0.0:
            raise ValueError(f"face_value must be positive, got {self.face_value}")
        if self.issue_date is not None and self.issue_date >= self.maturity_date:
            raise ValueError("issue_date must be strictly before maturity_date")
        if self.credit_tier is None:
            object.__setattr__(self, "credit_tier", infer_credit_tier(self.rating))

    @property
    def coupon_payment(self) -> float:
        """Single periodic coupon payment per `face_value`."""
        return self.face_value * (self.coupon_rate / float(self.frequency))

    def cashflow_schedule(self, settlement_date: date) -> CashflowSchedule:
        """Generate future cashflows, period times, and accrued interest as of `settlement_date`."""
        if settlement_date >= self.maturity_date:
            raise ValueError(
                f"Bond {self.bond_id} matured on {self.maturity_date} "
                f"(settlement_date={settlement_date})."
            )

        months_step = 12 // self.frequency
        preserve_eom = is_end_of_month(self.maturity_date)

        # Roll backward from maturity until we pass settlement_date
        future_dates_rev: list[date] = []
        k = 0
        while True:
            d = add_months(self.maturity_date, -k * months_step, preserve_eom=preserve_eom)
            if d > settlement_date:
                future_dates_rev.append(d)
                k += 1
            else:
                prev_coupon = d
                break

        payment_dates = tuple(reversed(future_dates_rev))
        next_coupon = payment_dates[0]

        # Respect issue_date if bond is in its first coupon period and issue_date > prev_coupon
        accrual_start = prev_coupon
        if self.issue_date is not None and self.issue_date > prev_coupon:
            accrual_start = self.issue_date

        acc_frac = accrual_period_fraction(
            prev_coupon=accrual_start,
            settlement_date=settlement_date,
            next_coupon=next_coupon,
            convention=self.day_count,
            frequency=self.frequency,
        )
        accrued = self.coupon_payment * acc_frac

        # Street-standard period-fraction timing:
        # First payment is (1 - acc_frac) periods away; subsequent payments are +1 period apart.
        n_flows = len(payment_dates)
        w0 = 1.0 - acc_frac
        periods = w0 + np.arange(n_flows, dtype=np.float64)
        times = periods / float(self.frequency)

        cashflows = np.full(n_flows, self.coupon_payment, dtype=np.float64)
        cashflows[-1] += self.face_value

        ttm = year_fraction(
            settlement_date,
            self.maturity_date,
            convention=DayCountConvention.ACT_ACT,
        )

        return CashflowSchedule(
            settlement_date=settlement_date,
            previous_coupon_date=prev_coupon,
            payment_dates=payment_dates,
            times=times,
            cashflows=cashflows,
            accrued_fraction=acc_frac,
            accrued_interest=accrued,
            time_to_maturity=ttm,
        )

    def accrued_interest(self, settlement_date: date) -> float:
        """Compute accrued interest per `face_value` as of `settlement_date`."""
        return self.cashflow_schedule(settlement_date).accrued_interest

    def dirty_price(self, clean_price: float, settlement_date: date) -> float:
        """Convert clean (flat) price to dirty (full/invoice) price."""
        return clean_price + self.accrued_interest(settlement_date)

    def clean_price(self, dirty_price: float, settlement_date: date) -> float:
        """Convert dirty (full/invoice) price to clean (flat) price."""
        return dirty_price - self.accrued_interest(settlement_date)


def make_par_treasury(
    tenor_years: float,
    par_yield: float,
    settlement_date: date,
    bond_id: str | None = None,
) -> FixedRateBond:
    """Construct an on-the-run par US Treasury note/bond for hedging at `tenor_years`."""
    months = int(round(tenor_years * 12))
    maturity = add_months(settlement_date, months, preserve_eom=is_end_of_month(settlement_date))
    label = bond_id or f"UST {int(tenor_years)}Y"
    return FixedRateBond(
        bond_id=label,
        issuer="US Treasury",
        coupon_rate=par_yield,
        maturity_date=maturity,
        issue_date=settlement_date,
        frequency=2,
        face_value=100.0,
        day_count=DayCountConvention.ACT_ACT,
        rating="UST",
        credit_tier="UST",
        sector="US Treasury",
    )
