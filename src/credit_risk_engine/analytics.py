"""Fixed-rate corporate bond pricing and risk analytics engine.

Implements:
- Clean / dirty pricing from YTM or Z-spread
- Yield to Maturity (YTM) via Brent's method
- G-Spread (spread over interpolated US Treasury par yield)
- Z-Spread via exact root-finding on P = sum_t CF_t / (1 + r_t + z)^t (annual or semiannual)
- Macaulay Duration, Modified Duration, and analytical Convexity
- DV01 (yield-based and Treasury-curve parallel), CS01 (Z-spread 1bp bump)
- Key-Rate DV01s across standard US Treasury hedging buckets (2Y, 5Y, 10Y, 30Y)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from credit_risk_engine.bond import CashflowSchedule, FixedRateBond
from credit_risk_engine.curves import DEFAULT_KEY_TENORS, TreasuryCurve

ZSpreadCompounding = Literal["annual", "semiannual"]


@dataclass(frozen=True)
class BondAnalytics:
    """Complete pricing, spread, and sensitivity profile for a single bond."""

    bond: FixedRateBond
    settlement_date: date
    time_to_maturity: float
    clean_price: float
    accrued_interest: float
    dirty_price: float
    ytm: float  # Decimal (e.g., 0.0585 = 5.85%)
    benchmark_par_yield: float  # Interpolated UST par yield at bond maturity (decimal)
    g_spread: float  # Decimal (ytm - benchmark_par_yield)
    z_spread: float  # Decimal
    z_spread_compounding: ZSpreadCompounding
    macaulay_duration: float  # Years
    modified_duration: float  # Years
    convexity: float  # Years^2
    dv01_per_100: float  # Yield DV01 per 100 face ($)
    curve_dv01_per_100: float  # Parallel Treasury curve DV01 per 100 face ($)
    cs01_per_100: float  # Credit spread 01 (Z-spread +1bp) per 100 face ($)
    krdv01_per_100: dict[float, float]  # Key-rate DV01 per 100 face ($) by tenor (2, 5, 10, 30)

    @property
    def g_spread_bps(self) -> float:
        return self.g_spread * 10_000.0

    @property
    def z_spread_bps(self) -> float:
        return self.z_spread * 10_000.0

    def scale_to_notional(self, notional: float) -> dict[str, float]:
        """Scale per-100-par dollar metrics to a position `notional` (USD face value)."""
        scale = notional / self.bond.face_value
        out: dict[str, float] = {
            "notional": notional,
            "market_value": self.dirty_price * scale,
            "clean_value": self.clean_price * scale,
            "accrued_value": self.accrued_interest * scale,
            "dv01": self.dv01_per_100 * scale,
            "curve_dv01": self.curve_dv01_per_100 * scale,
            "cs01": self.cs01_per_100 * scale,
        }
        for tenor, kr in self.krdv01_per_100.items():
            out[f"krdv01_{int(tenor)}y"] = kr * scale
        return out


def dirty_price_from_ytm(
    bond: FixedRateBond,
    ytm: float,
    settlement_date: date,
    schedule: CashflowSchedule | None = None,
) -> float:
    """Compute dirty (full) price per `bond.face_value` given periodic-compounded YTM."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    m = float(bond.frequency)
    base = 1.0 + ytm / m
    if base <= 0.0:
        raise ValueError(f"Invalid yield {ytm:.6f} for frequency {bond.frequency}: 1 + y/m <= 0.")
    discounts = base ** (-m * sched.times)
    return float(np.dot(sched.cashflows, discounts))


def clean_price_from_ytm(
    bond: FixedRateBond,
    ytm: float,
    settlement_date: date,
    schedule: CashflowSchedule | None = None,
) -> float:
    """Compute clean (flat) price per `bond.face_value` given YTM."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    return dirty_price_from_ytm(bond, ytm, settlement_date, sched) - sched.accrued_interest


def yield_to_maturity(
    bond: FixedRateBond,
    clean_price: float,
    settlement_date: date,
    schedule: CashflowSchedule | None = None,
) -> float:
    """Solve for street-convention Yield to Maturity (decimal) from clean price."""
    if clean_price <= 0.0:
        raise ValueError(f"clean_price must be positive, got {clean_price}")
    sched = schedule or bond.cashflow_schedule(settlement_date)
    target_dirty = clean_price + sched.accrued_interest
    m = float(bond.frequency)

    def objective(y: float) -> float:
        return dirty_price_from_ytm(bond, y, settlement_date, sched) - target_dirty

    low = max(-m + 1e-4, -0.50)
    high = 1.0

    # Expand brackets dynamically for deeply distressed HY or negative-yield bonds
    while objective(low) < 0.0 and low > -m + 1e-5:
        low = max(-m + 1e-5, low - 0.25)
    while objective(high) > 0.0 and high < 10.0:
        high *= 2.0

    return float(brentq(objective, low, high, xtol=1e-12, rtol=1e-12, maxiter=200))


def dirty_price_from_z_spread(
    bond: FixedRateBond,
    z_spread_val: float,
    curve: TreasuryCurve,
    settlement_date: date,
    compounding: ZSpreadCompounding = "annual",
    schedule: CashflowSchedule | None = None,
) -> float:
    """Compute dirty price from a Treasury zero curve plus constant Z-spread.

    - ``compounding="annual"`` (default):
      ``P = sum_t CF_t / (1 + r_t + z)^t``
    - ``compounding="semiannual"``:
      ``P = sum_t CF_t / (1 + (r_t + z) / m)^(m * t)``
    """
    sched = schedule or bond.cashflow_schedule(settlement_date)
    if compounding == "annual":
        spot = np.asarray(curve.spot_rate(sched.times, compounding="annual"), dtype=np.float64)
        base = 1.0 + spot + z_spread_val
        if np.any(base <= 0.0):
            raise ValueError("1 + r_t + z must be strictly positive for all cashflows.")
        discounts = base ** (-sched.times)
    elif compounding == "semiannual":
        m = float(bond.frequency)
        spot = np.asarray(curve.spot_rate(sched.times, compounding="semiannual"), dtype=np.float64)
        base = 1.0 + (spot + z_spread_val) / m
        if np.any(base <= 0.0):
            raise ValueError("1 + (r_t + z)/m must be strictly positive for all cashflows.")
        discounts = base ** (-m * sched.times)
    else:
        raise ValueError(f"Unsupported Z-spread compounding: {compounding!r}")

    return float(np.dot(sched.cashflows, discounts))


def clean_price_from_z_spread(
    bond: FixedRateBond,
    z_spread_val: float,
    curve: TreasuryCurve,
    settlement_date: date,
    compounding: ZSpreadCompounding = "annual",
    schedule: CashflowSchedule | None = None,
) -> float:
    """Compute clean price per `bond.face_value` from a Treasury curve and Z-spread."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    return (
        dirty_price_from_z_spread(bond, z_spread_val, curve, settlement_date, compounding, sched)
        - sched.accrued_interest
    )


def z_spread(
    bond: FixedRateBond,
    clean_price: float,
    curve: TreasuryCurve,
    settlement_date: date,
    compounding: ZSpreadCompounding = "annual",
    schedule: CashflowSchedule | None = None,
) -> float:
    """Solve for the zero-volatility spread ``z`` (decimal) over the Treasury spot curve.

    Under ``compounding="annual"`` (default), solves:
    ``P_dirty = sum_t CF_t / (1 + r_t + z)^t``.
    """
    if clean_price <= 0.0:
        raise ValueError(f"clean_price must be positive, got {clean_price}")
    sched = schedule or bond.cashflow_schedule(settlement_date)
    target_dirty = clean_price + sched.accrued_interest

    if compounding == "annual":
        spot = np.asarray(curve.spot_rate(sched.times, compounding="annual"), dtype=np.float64)
        min_z = -float(np.min(1.0 + spot)) + 1e-4

        def objective(z: float) -> float:
            discounts = (1.0 + spot + z) ** (-sched.times)
            return float(np.dot(sched.cashflows, discounts)) - target_dirty

    elif compounding == "semiannual":
        m = float(bond.frequency)
        spot = np.asarray(curve.spot_rate(sched.times, compounding="semiannual"), dtype=np.float64)
        min_z = -float(np.min(m + spot)) + 1e-4

        def objective(z: float) -> float:
            discounts = (1.0 + (spot + z) / m) ** (-m * sched.times)
            return float(np.dot(sched.cashflows, discounts)) - target_dirty

    else:
        raise ValueError(f"Unsupported Z-spread compounding: {compounding!r}")

    low = max(min_z, -0.20)
    high = 1.0
    while objective(low) < 0.0 and low > min_z + 1e-6:
        low = max(min_z + 1e-6, low - 0.15)
    while objective(high) > 0.0 and high < 10.0:
        high *= 2.0

    return float(brentq(objective, low, high, xtol=1e-12, rtol=1e-12, maxiter=200))


def g_spread(
    bond: FixedRateBond,
    ytm: float,
    curve: TreasuryCurve,
    settlement_date: date,
    schedule: CashflowSchedule | None = None,
) -> float:
    """Compute G-Spread (decimal): bond YTM minus interpolated UST par yield at exact maturity."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    ust_par = float(curve.par_yield(sched.time_to_maturity))
    return ytm - ust_par


def duration_and_convexity(
    bond: FixedRateBond,
    ytm: float,
    settlement_date: date,
    schedule: CashflowSchedule | None = None,
) -> tuple[float, float, float]:
    """Return `(macaulay_duration, modified_duration, convexity)` using exact analytical formulas."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    m = float(bond.frequency)
    factor = 1.0 + ytm / m
    if factor <= 0.0:
        raise ValueError(f"Invalid yield {ytm:.6f}: 1 + y/m <= 0.")

    pvs = sched.cashflows * (factor ** (-m * sched.times))
    dirty_p = float(np.sum(pvs))
    mac_dur = float(np.dot(sched.times, pvs) / dirty_p)
    mod_dur = mac_dur / factor
    convexity = float(np.dot(sched.times * (sched.times + 1.0 / m), pvs) / (dirty_p * factor**2))
    return mac_dur, mod_dur, convexity


def yield_dv01(
    bond: FixedRateBond,
    ytm: float,
    settlement_date: date,
    bump_bps: float = 1.0,
    schedule: CashflowSchedule | None = None,
) -> float:
    """Compute Yield DV01 per `bond.face_value` via central finite difference (+-bump_bps)."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    dy = bump_bps / 10_000.0
    p_up = dirty_price_from_ytm(bond, ytm + dy, settlement_date, sched)
    p_dn = dirty_price_from_ytm(bond, ytm - dy, settlement_date, sched)
    return float(-(p_up - p_dn) / (2.0 * bump_bps))


def cs01(
    bond: FixedRateBond,
    z_spread_val: float,
    curve: TreasuryCurve,
    settlement_date: date,
    bump_bps: float = 1.0,
    compounding: ZSpreadCompounding = "annual",
    schedule: CashflowSchedule | None = None,
) -> float:
    """Compute CS01 per `bond.face_value`: dollar price drop for a +1bp Z-spread widening."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    dz = bump_bps / 10_000.0
    p_up = dirty_price_from_z_spread(bond, z_spread_val + dz, curve, settlement_date, compounding, sched)
    p_dn = dirty_price_from_z_spread(bond, z_spread_val - dz, curve, settlement_date, compounding, sched)
    return float(-(p_up - p_dn) / (2.0 * bump_bps))


def curve_parallel_dv01(
    bond: FixedRateBond,
    z_spread_val: float,
    curve: TreasuryCurve,
    settlement_date: date,
    bump_bps: float = 1.0,
    compounding: ZSpreadCompounding = "annual",
    schedule: CashflowSchedule | None = None,
    shifted_curves: tuple[TreasuryCurve, TreasuryCurve] | None = None,
) -> float:
    """Compute Parallel Treasury Curve DV01 per `bond.face_value` holding Z-spread constant."""
    sched = schedule or bond.cashflow_schedule(settlement_date)
    if shifted_curves is not None:
        curve_up, curve_dn = shifted_curves
    else:
        curve_up = curve.parallel_shift(+bump_bps)
        curve_dn = curve.parallel_shift(-bump_bps)

    p_up = dirty_price_from_z_spread(bond, z_spread_val, curve_up, settlement_date, compounding, sched)
    p_dn = dirty_price_from_z_spread(bond, z_spread_val, curve_dn, settlement_date, compounding, sched)
    return float(-(p_up - p_dn) / (2.0 * bump_bps))


def key_rate_dv01(
    bond: FixedRateBond,
    z_spread_val: float,
    curve: TreasuryCurve,
    settlement_date: date,
    key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
    bump_bps: float = 1.0,
    compounding: ZSpreadCompounding = "annual",
    schedule: CashflowSchedule | None = None,
    precomputed_kr_curves: dict[float, tuple[TreasuryCurve, TreasuryCurve]] | None = None,
) -> dict[float, float]:
    """Compute Key-Rate DV01s per `bond.face_value` across `key_tenors` (default 2Y, 5Y, 10Y, 30Y).

    Each bucket bumps the corresponding tent function on the US Treasury par curve by ``+-bump_bps``,
    re-bootstraps the Treasury zero curve, and reprices the bond holding its Z-spread fixed.
    """
    sched = schedule or bond.cashflow_schedule(settlement_date)
    krdv01: dict[float, float] = {}
    for tenor in key_tenors:
        t_key = float(tenor)
        if precomputed_kr_curves is not None and t_key in precomputed_kr_curves:
            c_up, c_dn = precomputed_kr_curves[t_key]
        else:
            c_up = curve.key_rate_shift(t_key, +bump_bps, key_tenors=key_tenors)
            c_dn = curve.key_rate_shift(t_key, -bump_bps, key_tenors=key_tenors)

        p_up = dirty_price_from_z_spread(bond, z_spread_val, c_up, settlement_date, compounding, sched)
        p_dn = dirty_price_from_z_spread(bond, z_spread_val, c_dn, settlement_date, compounding, sched)
        krdv01[t_key] = float(-(p_up - p_dn) / (2.0 * bump_bps))
    return krdv01


def analyze_bond(
    bond: FixedRateBond,
    curve: TreasuryCurve,
    settlement_date: date | None = None,
    *,
    clean_price: float | None = None,
    ytm: float | None = None,
    z_spread_input: float | None = None,
    key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
    bump_bps: float = 1.0,
    z_spread_compounding: ZSpreadCompounding = "annual",
    precomputed_parallel_curves: tuple[TreasuryCurve, TreasuryCurve] | None = None,
    precomputed_kr_curves: dict[float, tuple[TreasuryCurve, TreasuryCurve]] | None = None,
) -> BondAnalytics:
    """Run full pricing, spread, duration/convexity, DV01, CS01, and KRDV01 analysis on a bond.

    Provide exactly one market quote: ``clean_price``, ``ytm`` (decimal), or ``z_spread_input`` (decimal).
    """
    quotes_provided = sum(x is not None for x in (clean_price, ytm, z_spread_input))
    if quotes_provided != 1:
        raise ValueError(
            "Provide exactly one of clean_price, ytm, or z_spread_input to analyze_bond()."
        )

    settle = settlement_date or curve.as_of_date
    sched = bond.cashflow_schedule(settle)

    if clean_price is not None:
        cp = float(clean_price)
        dp = cp + sched.accrued_interest
        bond_ytm = yield_to_maturity(bond, cp, settle, sched)
        bond_z = z_spread(bond, cp, curve, settle, compounding=z_spread_compounding, schedule=sched)
    elif ytm is not None:
        bond_ytm = float(ytm)
        dp = dirty_price_from_ytm(bond, bond_ytm, settle, sched)
        cp = dp - sched.accrued_interest
        bond_z = z_spread(bond, cp, curve, settle, compounding=z_spread_compounding, schedule=sched)
    else:
        assert z_spread_input is not None
        bond_z = float(z_spread_input)
        dp = dirty_price_from_z_spread(
            bond, bond_z, curve, settle, compounding=z_spread_compounding, schedule=sched
        )
        cp = dp - sched.accrued_interest
        bond_ytm = yield_to_maturity(bond, cp, settle, sched)

    bench_par = float(curve.par_yield(sched.time_to_maturity))
    bond_g = bond_ytm - bench_par
    mac_dur, mod_dur, conv = duration_and_convexity(bond, bond_ytm, settle, sched)
    y_dv01 = yield_dv01(bond, bond_ytm, settle, bump_bps=bump_bps, schedule=sched)
    c_dv01 = curve_parallel_dv01(
        bond,
        bond_z,
        curve,
        settle,
        bump_bps=bump_bps,
        compounding=z_spread_compounding,
        schedule=sched,
        shifted_curves=precomputed_parallel_curves,
    )
    bond_cs01 = cs01(
        bond,
        bond_z,
        curve,
        settle,
        bump_bps=bump_bps,
        compounding=z_spread_compounding,
        schedule=sched,
    )
    krs = key_rate_dv01(
        bond,
        bond_z,
        curve,
        settle,
        key_tenors=key_tenors,
        bump_bps=bump_bps,
        compounding=z_spread_compounding,
        schedule=sched,
        precomputed_kr_curves=precomputed_kr_curves,
    )

    return BondAnalytics(
        bond=bond,
        settlement_date=settle,
        time_to_maturity=sched.time_to_maturity,
        clean_price=cp,
        accrued_interest=sched.accrued_interest,
        dirty_price=dp,
        ytm=bond_ytm,
        benchmark_par_yield=bench_par,
        g_spread=bond_g,
        z_spread=bond_z,
        z_spread_compounding=z_spread_compounding,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=conv,
        dv01_per_100=y_dv01,
        curve_dv01_per_100=c_dv01,
        cs01_per_100=bond_cs01,
        krdv01_per_100=krs,
    )
