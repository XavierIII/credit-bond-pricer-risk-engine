"""Institutional bond pricing and risk analytics engine.

Computes:
- Clean Price, Accrued Interest, Dirty Price
- Yield to Maturity (YTM, bond-equivalent yield)
- G-Spread (vs interpolated US Treasury Par Yield Curve)
- Z-Spread (zero-volatility spread over bootstrapped UST spot curve)
- Macaulay Duration, Modified Duration, Effective Spread Duration
- Analytical Convexity
- Yield DV01, Curve-Parallel DV01, CS01 (Credit Spread 01)
- Key-Rate Durations (KRD) and Key-Rate DV01s (2Y, 5Y, 10Y, 30Y buckets)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Literal, Optional, Sequence

import numpy as np
from scipy.optimize import brentq

from credit_pricer.bond import CorporateBond, ParTreasuryInstrument
from credit_pricer.curve import (
    DEFAULT_KEY_RATE_TENORS,
    ParInterpMethod,
    TreasuryYieldCurve,
)

ZSpreadCompounding = Literal["semi_annual", "annual"]


@dataclass(frozen=True)
class BondAnalytics:
    """Complete single-bond valuation and risk analytics output (per 100 face)."""

    bond_id: str
    issuer: str
    sector: str
    rating: str
    credit_tier: str
    coupon_rate: float
    maturity_date: date
    time_to_maturity: float
    settlement_date: date

    clean_price: float
    accrued_interest: float
    dirty_price: float

    ytm: float  # decimal, e.g. 0.0565
    benchmark_ust_par_yield: float  # decimal
    g_spread_bps: float  # bps
    z_spread_bps: float  # bps
    z_spread_compounding: ZSpreadCompounding

    macaulay_duration: float  # years
    modified_duration: float  # years
    spread_duration: float  # years
    convexity: float  # years^2

    yield_dv01_per_100: float  # $ per 1bp yield shift per $100 par
    curve_dv01_per_100: float  # $ per 1bp parallel UST par shift per $100 par (fixed Z-spread)
    cs01_per_100: float  # $ per 1bp Z-spread shift per $100 par (fixed UST curve)

    key_rate_dv01_per_100: Dict[float, float]  # bucket tenor -> $ per 1bp per $100 par
    key_rate_durations: Dict[float, float]  # bucket tenor -> years


def price_from_yield(
    times: np.ndarray,
    amounts: np.ndarray,
    ytm: float,
    freq: int = 2,
) -> float:
    """Compute dirty price from periodic yield-to-maturity ``ytm``."""
    base = 1.0 + ytm / freq
    if base <= 0.0:
        raise ValueError(f"Invalid yield {ytm} for frequency {freq}: 1 + y/m <= 0.")
    discounts = base ** (-freq * times)
    return float(np.dot(amounts, discounts))


def solve_ytm(
    times: np.ndarray,
    amounts: np.ndarray,
    dirty_price: float,
    freq: int = 2,
) -> float:
    """Solve exact yield-to-maturity via Brent's root-finding algorithm."""
    if dirty_price <= 0.0:
        raise ValueError("dirty_price must be strictly positive.")

    def objective(y: float) -> float:
        return price_from_yield(times, amounts, y, freq=freq) - dirty_price

    low = -0.20 if freq == 1 else max(-freq + 1e-4, -0.50)
    high = 0.50
    f_low = objective(low)
    while objective(high) > 0.0 and high < 10.0:
        high *= 2.0
    if f_low < 0.0:
        low = -freq + 1e-4

    return float(brentq(objective, low, high, xtol=1e-12, rtol=1e-12, maxiter=200))


def price_from_z_spread(
    times: np.ndarray,
    amounts: np.ndarray,
    curve: TreasuryYieldCurve,
    z_spread: float,
    *,
    freq: int = 2,
    compounding: ZSpreadCompounding = "semi_annual",
) -> float:
    """Price cashflows by discounting along the bootstrapped UST zero curve + ``z_spread``."""
    if compounding == "semi_annual":
        zero_rates = np.asarray(curve.zero_rate(times, compounding="semi_annual"), dtype=float)
        base = 1.0 + (zero_rates + z_spread) / freq
        if np.any(base <= 0.0):
            raise ValueError("Discount base (1 + (r + z)/m) must remain positive.")
        discounts = base ** (-freq * times)
    elif compounding == "annual":
        zero_rates = np.asarray(curve.zero_rate(times, compounding="annual"), dtype=float)
        base = 1.0 + zero_rates + z_spread
        if np.any(base <= 0.0):
            raise ValueError("Discount base (1 + r + z) must remain positive.")
        discounts = base ** (-times)
    else:
        raise ValueError(f"Unsupported z_spread compounding: {compounding}")

    return float(np.dot(amounts, discounts))


def solve_z_spread(
    times: np.ndarray,
    amounts: np.ndarray,
    curve: TreasuryYieldCurve,
    dirty_price: float,
    *,
    freq: int = 2,
    compounding: ZSpreadCompounding = "semi_annual",
) -> float:
    """Solve exact zero-volatility spread ``z`` (in decimal) via Brent's method."""
    if dirty_price <= 0.0:
        raise ValueError("dirty_price must be strictly positive.")

    zero_rates = np.asarray(
        curve.zero_rate(times, compounding=compounding),
        dtype=float,
    )
    min_r = float(np.min(zero_rates))

    def objective(z: float) -> float:
        return (
            price_from_z_spread(
                times, amounts, curve, z, freq=freq, compounding=compounding
            )
            - dirty_price
        )

    low = max(-0.25, -min_r - (freq - 0.05) if compounding == "semi_annual" else -min_r - 0.90)
    high = 0.50
    while objective(high) > 0.0 and high < 10.0:
        high *= 2.0

    return float(brentq(objective, low, high, xtol=1e-12, rtol=1e-12, maxiter=200))


def duration_and_convexity(
    times: np.ndarray,
    amounts: np.ndarray,
    ytm: float,
    freq: int = 2,
) -> tuple[float, float, float]:
    """Compute exact analytical (Macaulay Duration, Modified Duration, Convexity)."""
    base = 1.0 + ytm / freq
    pvs = amounts * (base ** (-freq * times))
    dirty_price = float(np.sum(pvs))
    mac_dur = float(np.dot(times, pvs) / dirty_price)
    mod_dur = mac_dur / base
    convexity = float(np.dot(times * (times + 1.0 / freq), pvs) / (dirty_price * (base**2)))
    return mac_dur, mod_dur, convexity


def analyze_bond(
    bond: CorporateBond,
    curve: TreasuryYieldCurve,
    settlement_date: Optional[date] = None,
    *,
    clean_price: Optional[float] = None,
    z_spread_bps: Optional[float] = None,
    key_tenors: Sequence[float] = DEFAULT_KEY_RATE_TENORS,
    bump_bps: float = 1.0,
    z_compounding: ZSpreadCompounding = "semi_annual",
    g_spread_interp: ParInterpMethod = "linear",
) -> BondAnalytics:
    """Compute full valuation, spread, duration, convexity, DV01, CS01, and KRDV01 for a bond."""
    settle = settlement_date or curve.as_of_date
    _, times, amounts = bond.cashflows(settle)
    ttm = float(times[-1])
    ai = bond.accrued_interest(settle)

    eff_clean = clean_price if clean_price is not None else bond.market_clean_price
    eff_z_bps = z_spread_bps if z_spread_bps is not None else bond.quoted_z_spread_bps

    if eff_clean is not None:
        dirty_price = float(eff_clean) + ai
        clean_px = float(eff_clean)
        z_spread = solve_z_spread(
            times, amounts, curve, dirty_price, freq=bond.freq, compounding=z_compounding
        )
    elif eff_z_bps is not None:
        z_spread = float(eff_z_bps) * 1e-4
        dirty_price = price_from_z_spread(
            times, amounts, curve, z_spread, freq=bond.freq, compounding=z_compounding
        )
        clean_px = dirty_price - ai
    else:
        raise ValueError(
            f"Bond {bond.bond_id}: supply either clean_price or z_spread_bps."
        )

    ytm = solve_ytm(times, amounts, dirty_price, freq=bond.freq)
    benchmark_ust = float(curve.par_yield(ttm, method=g_spread_interp))
    g_spread_bps = (ytm - benchmark_ust) * 1e4
    z_spread_out_bps = z_spread * 1e4

    mac_dur, mod_dur, convexity = duration_and_convexity(times, amounts, ytm, freq=bond.freq)
    yield_dv01_per_100 = mod_dur * dirty_price * 1e-4

    curve_up = curve.parallel_shift(+bump_bps)
    curve_dn = curve.parallel_shift(-bump_bps)
    p_curve_up = price_from_z_spread(
        times, amounts, curve_up, z_spread, freq=bond.freq, compounding=z_compounding
    )
    p_curve_dn = price_from_z_spread(
        times, amounts, curve_dn, z_spread, freq=bond.freq, compounding=z_compounding
    )
    curve_dv01_per_100 = (p_curve_dn - p_curve_up) / (2.0 * bump_bps)

    dz = bump_bps * 1e-4
    p_z_up = price_from_z_spread(
        times, amounts, curve, z_spread + dz, freq=bond.freq, compounding=z_compounding
    )
    p_z_dn = price_from_z_spread(
        times, amounts, curve, z_spread - dz, freq=bond.freq, compounding=z_compounding
    )
    cs01_per_100 = (p_z_dn - p_z_up) / (2.0 * bump_bps)
    spread_duration = cs01_per_100 / (dirty_price * 1e-4)

    kr_dv01: Dict[float, float] = {}
    kr_dur: Dict[float, float] = {}
    for kt in key_tenors:
        c_up = curve.key_rate_shift(kt, +bump_bps, key_tenors=key_tenors)
        c_dn = curve.key_rate_shift(kt, -bump_bps, key_tenors=key_tenors)
        p_up = price_from_z_spread(
            times, amounts, c_up, z_spread, freq=bond.freq, compounding=z_compounding
        )
        p_dn = price_from_z_spread(
            times, amounts, c_dn, z_spread, freq=bond.freq, compounding=z_compounding
        )
        dv01_k = (p_dn - p_up) / (2.0 * bump_bps)
        kr_dv01[float(kt)] = dv01_k
        kr_dur[float(kt)] = dv01_k / (dirty_price * 1e-4)

    return BondAnalytics(
        bond_id=bond.bond_id,
        issuer=bond.issuer,
        sector=bond.sector,
        rating=bond.rating,
        credit_tier=bond.credit_tier or "HY",
        coupon_rate=bond.coupon_rate,
        maturity_date=bond.maturity_date,
        time_to_maturity=ttm,
        settlement_date=settle,
        clean_price=clean_px,
        accrued_interest=ai,
        dirty_price=dirty_price,
        ytm=ytm,
        benchmark_ust_par_yield=benchmark_ust,
        g_spread_bps=g_spread_bps,
        z_spread_bps=z_spread_out_bps,
        z_spread_compounding=z_compounding,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        spread_duration=spread_duration,
        convexity=convexity,
        yield_dv01_per_100=yield_dv01_per_100,
        curve_dv01_per_100=curve_dv01_per_100,
        cs01_per_100=cs01_per_100,
        key_rate_dv01_per_100=kr_dv01,
        key_rate_durations=kr_dur,
    )


def analyze_par_treasury(
    tenor_years: float,
    curve: TreasuryYieldCurve,
    *,
    key_tenors: Sequence[float] = DEFAULT_KEY_RATE_TENORS,
    bump_bps: float = 1.0,
) -> Dict[str, object]:
    """Price an On-The-Run par US Treasury and compute its DV01 and Key-Rate DV01 vector."""
    par_coupon = float(curve.par_yield(tenor_years, method="pchip"))
    tsy = ParTreasuryInstrument(tenor_years=tenor_years, coupon_rate=par_coupon)
    times, amounts = tsy.cashflows()

    base_price = float(np.dot(amounts, curve.discount_factor(times)))
    mac_dur, mod_dur, convexity = duration_and_convexity(
        times, amounts, par_coupon, freq=tsy.freq
    )

    p_up = float(np.dot(amounts, curve.parallel_shift(+bump_bps).discount_factor(times)))
    p_dn = float(np.dot(amounts, curve.parallel_shift(-bump_bps).discount_factor(times)))
    curve_dv01_per_100 = (p_dn - p_up) / (2.0 * bump_bps)

    kr_dv01: Dict[float, float] = {}
    for kt in key_tenors:
        c_up = curve.key_rate_shift(kt, +bump_bps, key_tenors=key_tenors)
        c_dn = curve.key_rate_shift(kt, -bump_bps, key_tenors=key_tenors)
        pk_up = float(np.dot(amounts, c_up.discount_factor(times)))
        pk_dn = float(np.dot(amounts, c_dn.discount_factor(times)))
        kr_dv01[float(kt)] = (pk_dn - pk_up) / (2.0 * bump_bps)

    return {
        "instrument": tsy,
        "tenor_years": float(tenor_years),
        "label": tsy.label,
        "par_coupon": par_coupon,
        "price": base_price,
        "modified_duration": mod_dur,
        "macaulay_duration": mac_dur,
        "convexity": convexity,
        "curve_dv01_per_100": curve_dv01_per_100,
        "key_rate_dv01_per_100": kr_dv01,
    }
