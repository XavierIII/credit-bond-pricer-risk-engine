"""Credit Bond Pricer & Risk Engine.

Institutional fixed-rate IG/HY corporate bond pricing, US Treasury curve bootstrapping
from FRED, spread & sensitivity analytics (YTM, G-Spread, Z-Spread, Modified Duration,
Convexity, DV01, CS01, KRDV01), and exact multi-bucket US Treasury hedge sizing.
"""

from credit_risk_engine.analytics import (
    BondAnalytics,
    analyze_bond,
    clean_price_from_ytm,
    clean_price_from_z_spread,
    cs01,
    curve_parallel_dv01,
    dirty_price_from_ytm,
    dirty_price_from_z_spread,
    duration_and_convexity,
    g_spread,
    key_rate_dv01,
    yield_dv01,
    yield_to_maturity,
    z_spread,
)
from credit_risk_engine.bond import CashflowSchedule, FixedRateBond, make_par_treasury
from credit_risk_engine.conventions import DayCountConvention
from credit_risk_engine.curves import DEFAULT_KEY_TENORS, TreasuryCurve, key_rate_tent_weights
from credit_risk_engine.fred_client import (
    FRED_TREASURY_SERIES,
    FredTreasuryClient,
    load_curve_from_csv,
)
from credit_risk_engine.hedging import TreasuryHedgeResult, compute_treasury_hedges
from credit_risk_engine.portfolio import (
    PortfolioPosition,
    PortfolioRiskEngine,
    PortfolioRiskReport,
    load_portfolio_csv,
)
from credit_risk_engine.report import export_report_artifacts, format_desk_report

__all__ = [
    "BondAnalytics",
    "CashflowSchedule",
    "DEFAULT_KEY_TENORS",
    "DayCountConvention",
    "FRED_TREASURY_SERIES",
    "FixedRateBond",
    "FredTreasuryClient",
    "PortfolioPosition",
    "PortfolioRiskEngine",
    "PortfolioRiskReport",
    "TreasuryCurve",
    "TreasuryHedgeResult",
    "analyze_bond",
    "clean_price_from_ytm",
    "clean_price_from_z_spread",
    "compute_treasury_hedges",
    "cs01",
    "curve_parallel_dv01",
    "dirty_price_from_ytm",
    "dirty_price_from_z_spread",
    "duration_and_convexity",
    "export_report_artifacts",
    "format_desk_report",
    "g_spread",
    "key_rate_dv01",
    "key_rate_tent_weights",
    "load_curve_from_csv",
    "load_portfolio_csv",
    "make_par_treasury",
    "yield_dv01",
    "yield_to_maturity",
    "z_spread",
]
