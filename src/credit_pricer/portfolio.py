"""Portfolio risk aggregation, key-rate bucketing, and exact US Treasury hedging."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from credit_pricer.analytics import (
    BondAnalytics,
    ZSpreadCompounding,
    analyze_bond,
    analyze_par_treasury,
    price_from_z_spread,
)
from credit_pricer.bond import CorporateBond, ParTreasuryInstrument
from credit_pricer.conventions import DayCountConvention
from credit_pricer.curve import (
    DEFAULT_KEY_RATE_TENORS,
    ParInterpMethod,
    TreasuryYieldCurve,
)


@dataclass(frozen=True)
class PortfolioPosition:
    """A corporate bond holding with signed face/par notional (positive=long, negative=short)."""

    bond: CorporateBond
    notional: float  # USD face value (e.g. 5_000_000.0 for $5MM long)


@dataclass(frozen=True)
class PositionRisk:
    """Position-level valuation and dollar risk metrics."""

    position: PortfolioPosition
    analytics: BondAnalytics
    market_value: float
    clean_market_value: float
    accrued_dollars: float
    yield_dv01: float
    curve_dv01: float
    cs01: float
    key_rate_dv01: Dict[float, float]


@dataclass(frozen=True)
class TreasuryHedgeAllocation:
    """Exact US Treasury hedge allocation for a single benchmark tenor bucket."""

    tenor_years: float
    benchmark_label: str
    par_coupon: float
    ust_modified_duration: float
    ust_dv01_per_1mm: float
    portfolio_bucket_dv01: float
    exact_hedge_notional: float
    naive_bucket_notional: float
    hedge_bucket_dv01: float
    post_hedge_residual_dv01: float


@dataclass(frozen=True)
class StressScenarioResult:
    """Full nonlinear repricing P&L check for unhedged vs Treasury-hedged portfolio."""

    scenario_name: str
    unhedged_pnl: float
    hedge_pnl: float
    net_hedged_pnl: float
    hedge_effectiveness_pct: float


@dataclass(frozen=True)
class PortfolioRiskReport:
    """Aggregated portfolio valuation, risk buckets, exact Treasury hedges, and stress tests."""

    as_of_date: date
    settlement_date: date
    key_tenors: tuple[float, ...]
    positions: List[PositionRisk]
    total_notional: float
    total_market_value: float
    total_accrued: float
    weighted_avg_ytm: float
    weighted_avg_g_spread_bps: float
    weighted_avg_z_spread_bps: float
    weighted_avg_mod_duration: float
    weighted_avg_convexity: float
    total_yield_dv01: float
    total_curve_dv01: float
    total_cs01: float
    bucket_dv01: Dict[float, float]
    sum_bucket_dv01: float
    hedge_matrix: np.ndarray
    hedge_allocations: List[TreasuryHedgeAllocation]
    total_hedge_notional: float
    post_hedge_parallel_dv01: float
    stress_scenarios: List[StressScenarioResult]

    def positions_dataframe(self) -> pd.DataFrame:
        rows = []
        for pr in self.positions:
            a = pr.analytics
            row = {
                "bond_id": a.bond_id,
                "issuer": a.issuer,
                "sector": a.sector,
                "rating": a.rating,
                "tier": a.credit_tier,
                "notional": pr.position.notional,
                "coupon_pct": a.coupon_rate * 100.0,
                "maturity": a.maturity_date.isoformat(),
                "ttm_yrs": a.time_to_maturity,
                "clean_px": a.clean_price,
                "accrued": a.accrued_interest,
                "dirty_px": a.dirty_price,
                "market_value": pr.market_value,
                "ytm_pct": a.ytm * 100.0,
                "ust_par_pct": a.benchmark_ust_par_yield * 100.0,
                "g_spread_bps": a.g_spread_bps,
                "z_spread_bps": a.z_spread_bps,
                "mod_dur": a.modified_duration,
                "convexity": a.convexity,
                "dv01": pr.curve_dv01,
                "yield_dv01": pr.yield_dv01,
                "cs01": pr.cs01,
            }
            for kt in self.key_tenors:
                row[f"krdv01_{kt:g}y"] = pr.key_rate_dv01[kt]
            rows.append(row)
        return pd.DataFrame(rows)

    def tier_breakdown_dataframe(self) -> pd.DataFrame:
        df = self.positions_dataframe()
        if df.empty:
            return pd.DataFrame()

        grouped_rows = []
        for tier, grp in df.groupby("tier", sort=False):
            mv = grp["market_value"].sum()
            abs_mv = grp["market_value"].abs().sum()
            weights = grp["market_value"].abs() / abs_mv if abs_mv > 0 else np.zeros(len(grp))
            row = {
                "tier": tier,
                "bond_count": len(grp),
                "notional": grp["notional"].sum(),
                "market_value": mv,
                "wavg_ytm_pct": float(np.dot(weights, grp["ytm_pct"])),
                "wavg_z_spread_bps": float(np.dot(weights, grp["z_spread_bps"])),
                "wavg_g_spread_bps": float(np.dot(weights, grp["g_spread_bps"])),
                "wavg_mod_dur": float(np.dot(weights, grp["mod_dur"])),
                "total_dv01": grp["dv01"].sum(),
                "total_cs01": grp["cs01"].sum(),
            }
            for kt in self.key_tenors:
                row[f"krdv01_{kt:g}y"] = grp[f"krdv01_{kt:g}y"].sum()
            grouped_rows.append(row)
        return pd.DataFrame(grouped_rows)

    def hedge_ticket_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "bucket": f"{h.tenor_years:g}Y",
                "benchmark": h.benchmark_label,
                "ust_par_coupon_pct": h.par_coupon * 100.0,
                "ust_mod_dur": h.ust_modified_duration,
                "ust_dv01_per_1mm": h.ust_dv01_per_1mm,
                "port_krdv01": h.portfolio_bucket_dv01,
                "exact_hedge_notional": h.exact_hedge_notional,
                "naive_hedge_notional": h.naive_bucket_notional,
                "hedge_krdv01_offset": h.hedge_bucket_dv01,
                "residual_krdv01": h.post_hedge_residual_dv01,
            }
            for h in self.hedge_allocations
        ]
        return pd.DataFrame(rows)

    def stress_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "scenario": s.scenario_name,
                    "unhedged_pnl": s.unhedged_pnl,
                    "ust_hedge_pnl": s.hedge_pnl,
                    "net_hedged_pnl": s.net_hedged_pnl,
                    "hedge_effectiveness_pct": s.hedge_effectiveness_pct,
                }
                for s in self.stress_scenarios
            ]
        )


def analyze_portfolio(
    positions: Sequence[PortfolioPosition],
    curve: TreasuryYieldCurve,
    settlement_date: Optional[date] = None,
    *,
    key_tenors: Sequence[float] = DEFAULT_KEY_RATE_TENORS,
    bump_bps: float = 1.0,
    z_compounding: ZSpreadCompounding = "semi_annual",
    g_spread_interp: ParInterpMethod = "linear",
) -> PortfolioRiskReport:
    """Price every corporate bond, aggregate bucket risk, and solve exact UST hedge notionals."""
    if not positions:
        raise ValueError("Portfolio must contain at least one position.")

    settle = settlement_date or curve.as_of_date
    k_tuple = tuple(float(k) for k in key_tenors)
    n_buckets = len(k_tuple)

    pos_risks: List[PositionRisk] = []
    bucket_dv01: Dict[float, float] = {kt: 0.0 for kt in k_tuple}

    for pos in positions:
        analytics = analyze_bond(
            pos.bond,
            curve,
            settlement_date=settle,
            key_tenors=k_tuple,
            bump_bps=bump_bps,
            z_compounding=z_compounding,
            g_spread_interp=g_spread_interp,
        )
        scale = pos.notional / pos.bond.face_value
        mv = analytics.dirty_price * scale
        clean_mv = analytics.clean_price * scale
        accrued_usd = analytics.accrued_interest * scale
        y_dv01 = analytics.yield_dv01_per_100 * scale
        c_dv01 = analytics.curve_dv01_per_100 * scale
        cs01 = analytics.cs01_per_100 * scale
        pos_kr = {kt: analytics.key_rate_dv01_per_100[kt] * scale for kt in k_tuple}

        for kt in k_tuple:
            bucket_dv01[kt] += pos_kr[kt]

        pos_risks.append(
            PositionRisk(
                position=pos,
                analytics=analytics,
                market_value=mv,
                clean_market_value=clean_mv,
                accrued_dollars=accrued_usd,
                yield_dv01=y_dv01,
                curve_dv01=c_dv01,
                cs01=cs01,
                key_rate_dv01=pos_kr,
            )
        )

    total_notional = sum(p.position.notional for p in pos_risks)
    total_mv = sum(p.market_value for p in pos_risks)
    total_accrued = sum(p.accrued_dollars for p in pos_risks)
    total_y_dv01 = sum(p.yield_dv01 for p in pos_risks)
    total_c_dv01 = sum(p.curve_dv01 for p in pos_risks)
    total_cs01 = sum(p.cs01 for p in pos_risks)
    sum_bucket = sum(bucket_dv01.values())

    denom = sum(abs(p.market_value) for p in pos_risks)
    weights = np.array(
        [abs(p.market_value) / denom if denom > 0 else 0.0 for p in pos_risks],
        dtype=float,
    )
    wavg_ytm = float(np.dot(weights, [p.analytics.ytm for p in pos_risks]))
    wavg_g = float(np.dot(weights, [p.analytics.g_spread_bps for p in pos_risks]))
    wavg_z = float(np.dot(weights, [p.analytics.z_spread_bps for p in pos_risks]))
    wavg_dur = float(np.dot(weights, [p.analytics.modified_duration for p in pos_risks]))
    wavg_conv = float(np.dot(weights, [p.analytics.convexity for p in pos_risks]))

    ust_info = [
        analyze_par_treasury(kt, curve, key_tenors=k_tuple, bump_bps=bump_bps)
        for kt in k_tuple
    ]

    H = np.zeros((n_buckets, n_buckets), dtype=float)
    for j, info in enumerate(ust_info):
        kr_map = info["key_rate_dv01_per_100"]
        assert isinstance(kr_map, dict)
        for i, kt_row in enumerate(k_tuple):
            H[i, j] = float(kr_map[kt_row]) / 100.0

    p_vec = np.array([bucket_dv01[kt] for kt in k_tuple], dtype=float)
    exact_notionals = np.linalg.solve(H, -p_vec)
    hedge_kr_offset = H @ exact_notionals
    residuals = p_vec + hedge_kr_offset

    ust_parallel_dv01_per_dollar = np.array(
        [float(info["curve_dv01_per_100"]) / 100.0 for info in ust_info], dtype=float
    )
    post_hedge_parallel_dv01 = float(
        total_c_dv01 + np.dot(ust_parallel_dv01_per_dollar, exact_notionals)
    )

    hedge_allocs: List[TreasuryHedgeAllocation] = []
    for idx, (kt, info) in enumerate(zip(k_tuple, ust_info)):
        ust_dv01_per_dollar = float(info["curve_dv01_per_100"]) / 100.0
        naive_notional = -p_vec[idx] / ust_dv01_per_dollar if ust_dv01_per_dollar != 0 else 0.0
        hedge_allocs.append(
            TreasuryHedgeAllocation(
                tenor_years=kt,
                benchmark_label=str(info["label"]),
                par_coupon=float(info["par_coupon"]),
                ust_modified_duration=float(info["modified_duration"]),
                ust_dv01_per_1mm=ust_dv01_per_dollar * 1_000_000.0,
                portfolio_bucket_dv01=float(p_vec[idx]),
                exact_hedge_notional=float(exact_notionals[idx]),
                naive_bucket_notional=float(naive_notional),
                hedge_bucket_dv01=float(hedge_kr_offset[idx]),
                post_hedge_residual_dv01=float(residuals[idx]),
            )
        )

    ust_instruments: List[ParTreasuryInstrument] = [
        info["instrument"] for info in ust_info  # type: ignore[misc]
    ]
    stress_scenarios = _run_hedge_stress_scenarios(
        pos_risks=pos_risks,
        ust_instruments=ust_instruments,
        hedge_notionals=exact_notionals,
        base_curve=curve,
        settlement_date=settle,
        key_tenors=k_tuple,
        z_compounding=z_compounding,
    )

    return PortfolioRiskReport(
        as_of_date=curve.as_of_date,
        settlement_date=settle,
        key_tenors=k_tuple,
        positions=pos_risks,
        total_notional=total_notional,
        total_market_value=total_mv,
        total_accrued=total_accrued,
        weighted_avg_ytm=wavg_ytm,
        weighted_avg_g_spread_bps=wavg_g,
        weighted_avg_z_spread_bps=wavg_z,
        weighted_avg_mod_duration=wavg_dur,
        weighted_avg_convexity=wavg_conv,
        total_yield_dv01=total_y_dv01,
        total_curve_dv01=total_c_dv01,
        total_cs01=total_cs01,
        bucket_dv01=bucket_dv01,
        sum_bucket_dv01=sum_bucket,
        hedge_matrix=H,
        hedge_allocations=hedge_allocs,
        total_hedge_notional=float(np.sum(exact_notionals)),
        post_hedge_parallel_dv01=post_hedge_parallel_dv01,
        stress_scenarios=stress_scenarios,
    )


def _run_hedge_stress_scenarios(
    *,
    pos_risks: Sequence[PositionRisk],
    ust_instruments: Sequence[ParTreasuryInstrument],
    hedge_notionals: np.ndarray,
    base_curve: TreasuryYieldCurve,
    settlement_date: date,
    key_tenors: Sequence[float],
    z_compounding: ZSpreadCompounding,
) -> List[StressScenarioResult]:
    """Reprice the full corporate book + UST hedge portfolio under curve shocks."""

    def _build_steepener(short_bps: float, long_bps: float) -> TreasuryYieldCurve:
        c = base_curve
        if 2.0 in key_tenors:
            c = c.key_rate_shift(2.0, short_bps, key_tenors=key_tenors)
        if 5.0 in key_tenors:
            c = c.key_rate_shift(5.0, 0.35 * short_bps + 0.65 * long_bps, key_tenors=key_tenors)
        if 10.0 in key_tenors:
            c = c.key_rate_shift(10.0, long_bps, key_tenors=key_tenors)
        if 30.0 in key_tenors:
            c = c.key_rate_shift(30.0, long_bps, key_tenors=key_tenors)
        return c

    scenarios = [
        ("Parallel +1bp UST", base_curve.parallel_shift(+1.0)),
        ("Parallel +25bp UST", base_curve.parallel_shift(+25.0)),
        ("Parallel -25bp UST", base_curve.parallel_shift(-25.0)),
        ("Bear Steepener (2Y 0bp / 10Y-30Y +25bp)", _build_steepener(0.0, +25.0)),
        ("Bull Flattener (2Y +10bp / 10Y-30Y -20bp)", _build_steepener(+10.0, -20.0)),
    ]

    bond_cfs = []
    for pr in pos_risks:
        _, times, amounts = pr.position.bond.cashflows(settlement_date)
        scale = pr.position.notional / pr.position.bond.face_value
        z_dec = pr.analytics.z_spread_bps * 1e-4
        bond_cfs.append((times, amounts, pr.position.bond.freq, z_dec, scale, pr.market_value))

    ust_cfs = []
    for inst, notional in zip(ust_instruments, hedge_notionals):
        times, amounts = inst.cashflows()
        base_px = float(np.dot(amounts, base_curve.discount_factor(times)))
        ust_cfs.append((times, amounts, notional / inst.face_value, base_px * (notional / inst.face_value)))

    results: List[StressScenarioResult] = []
    for name, shocked_curve in scenarios:
        unhedged_pnl = 0.0
        for times, amounts, freq, z_dec, scale, base_mv in bond_cfs:
            shocked_dirty = price_from_z_spread(
                times, amounts, shocked_curve, z_dec, freq=freq, compounding=z_compounding
            )
            unhedged_pnl += shocked_dirty * scale - base_mv

        hedge_pnl = 0.0
        for times, amounts, scale, base_mv in ust_cfs:
            shocked_px = float(np.dot(amounts, shocked_curve.discount_factor(times)))
            hedge_pnl += shocked_px * scale - base_mv

        net_pnl = unhedged_pnl + hedge_pnl
        eff_pct = (
            (1.0 - abs(net_pnl) / abs(unhedged_pnl)) * 100.0
            if abs(unhedged_pnl) > 1e-9
            else 100.0
        )
        results.append(
            StressScenarioResult(
                scenario_name=name,
                unhedged_pnl=unhedged_pnl,
                hedge_pnl=hedge_pnl,
                net_hedged_pnl=net_pnl,
                hedge_effectiveness_pct=eff_pct,
            )
        )

    return results


def load_portfolio_csv(path: str | Path) -> List[PortfolioPosition]:
    """Load corporate bond positions from a CSV file (accepts notional or notional_usd)."""
    df = pd.read_csv(path)
    positions: List[PortfolioPosition] = []

    for _, row in df.iterrows():
        if "coupon_rate" in df.columns and pd.notna(row["coupon_rate"]):
            cpn = float(row["coupon_rate"])
        elif "coupon_pct" in df.columns and pd.notna(row["coupon_pct"]):
            cpn = float(row["coupon_pct"]) / 100.0
        else:
            raise ValueError(f"Missing coupon_pct / coupon_rate in row: {row.to_dict()}")

        clean_px = (
            float(row["clean_price"])
            if "clean_price" in df.columns and pd.notna(row["clean_price"])
            else None
        )
        z_bps = (
            float(row["z_spread_bps"])
            if "z_spread_bps" in df.columns and pd.notna(row["z_spread_bps"])
            else None
        )
        tier = (
            str(row["credit_tier"]).strip().upper()
            if "credit_tier" in df.columns and pd.notna(row["credit_tier"])
            else None
        )
        dc_str = (
            str(row["day_count"]).strip()
            if "day_count" in df.columns and pd.notna(row["day_count"])
            else DayCountConvention.THIRTY_360_US.value
        )
        freq = (
            int(row["freq"])
            if "freq" in df.columns and pd.notna(row["freq"])
            else (
                int(row["frequency"])
                if "frequency" in df.columns and pd.notna(row["frequency"])
                else 2
            )
        )
        notional_val = (
            float(row["notional"])
            if "notional" in df.columns and pd.notna(row["notional"])
            else float(row["notional_usd"])
        )

        bond = CorporateBond(
            bond_id=str(row["bond_id"]).strip(),
            issuer=str(row["issuer"]).strip(),
            sector=str(row.get("sector", "Corporate")).strip(),
            rating=str(row.get("rating", "BBB")).strip(),
            credit_tier=tier,  # type: ignore[arg-type]
            coupon_rate=cpn,
            maturity_date=date.fromisoformat(str(row["maturity_date"]).strip()),
            freq=freq,
            day_count=DayCountConvention(dc_str),
            market_clean_price=clean_px,
            quoted_z_spread_bps=z_bps,
        )
        positions.append(PortfolioPosition(bond=bond, notional=notional_val))

    return positions
