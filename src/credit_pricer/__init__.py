"""Institutional Credit Bond Pricer & US Treasury Key-Rate Risk Engine."""

from credit_pricer.analytics import (
    BondAnalytics,
    analyze_bond,
    analyze_par_treasury,
    duration_and_convexity,
    price_from_yield,
    price_from_z_spread,
    solve_ytm,
    solve_z_spread,
)
from credit_pricer.bond import CorporateBond, ParTreasuryInstrument, infer_credit_tier
from credit_pricer.conventions import (
    CouponSchedule,
    DayCountConvention,
    accrued_interest,
    generate_coupon_schedule,
    year_fraction,
)
from credit_pricer.curve import (
    DEFAULT_KEY_RATE_TENORS,
    TreasuryYieldCurve,
    key_rate_tent_weight,
)
from credit_pricer.fred_client import (
    FRED_TREASURY_SERIES,
    FredClientError,
    FredTreasuryClient,
    ParCurveSnapshot,
    default_offline_par_curve,
    load_par_curve_from_csv,
    save_par_curve_to_csv,
)
from credit_pricer.portfolio import (
    PortfolioPosition,
    PortfolioRiskReport,
    PositionRisk,
    StressScenarioResult,
    TreasuryHedgeAllocation,
    analyze_portfolio,
    load_portfolio_csv,
)

__all__ = [
    "BondAnalytics",
    "CorporateBond",
    "CouponSchedule",
    "DEFAULT_KEY_RATE_TENORS",
    "DayCountConvention",
    "FRED_TREASURY_SERIES",
    "FredClientError",
    "FredTreasuryClient",
    "ParCurveSnapshot",
    "ParTreasuryInstrument",
    "PortfolioPosition",
    "PortfolioRiskReport",
    "PositionRisk",
    "StressScenarioResult",
    "TreasuryHedgeAllocation",
    "TreasuryYieldCurve",
    "accrued_interest",
    "analyze_bond",
    "analyze_par_treasury",
    "analyze_portfolio",
    "default_offline_par_curve",
    "duration_and_convexity",
    "generate_coupon_schedule",
    "infer_credit_tier",
    "key_rate_tent_weight",
    "load_par_curve_from_csv",
    "load_portfolio_csv",
    "price_from_yield",
    "price_from_z_spread",
    "save_par_curve_to_csv",
    "solve_ytm",
    "solve_z_spread",
    "year_fraction",
]
