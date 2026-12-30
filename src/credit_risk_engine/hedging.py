"""Exact US Treasury key-rate hedging engine (2Y, 5Y, 10Y, 30Y).

Constructs on-the-run par US Treasury hedge benchmarks at each key tenor, builds the
full key-rate DV01 Jacobian matrix H (capturing intermediate coupon spillover across
buckets), and solves H @ w = -k_portfolio for exact US Treasury hedge notionals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from credit_risk_engine.analytics import BondAnalytics, ZSpreadCompounding, analyze_bond
from credit_risk_engine.bond import make_par_treasury
from credit_risk_engine.curves import DEFAULT_KEY_TENORS, TreasuryCurve


@dataclass(frozen=True)
class TreasuryHedgeResult:
    """Output of the exact multi-bucket US Treasury key-rate hedge solver."""

    as_of_date: date
    key_tenors: tuple[float, ...]
    hedge_table: pd.DataFrame
    jacobian_per_mm: pd.DataFrame  # Rows = KR buckets, Cols = UST instruments ($/bp per $1M face)
    hedge_notionals_usd: dict[float, float]
    portfolio_krdv01: dict[float, float]
    hedge_krdv01: dict[float, float]
    residual_krdv01: dict[float, float]
    portfolio_curve_dv01: float
    hedge_curve_dv01: float
    net_curve_dv01: float
    total_gross_hedge_notional_usd: float
    total_net_hedge_notional_usd: float
    condition_number: float


def compute_treasury_hedges(
    portfolio_krdv01: Mapping[float, float],
    curve: TreasuryCurve,
    settlement_date: date | None = None,
    key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
    bump_bps: float = 1.0,
    z_spread_compounding: ZSpreadCompounding = "annual",
    precomputed_parallel_curves: tuple[TreasuryCurve, TreasuryCurve] | None = None,
    precomputed_kr_curves: dict[float, tuple[TreasuryCurve, TreasuryCurve]] | None = None,
    portfolio_curve_dv01: float | None = None,
) -> TreasuryHedgeResult:
    """Solve for exact US Treasury hedge notionals neutralizing KRDV01 in every bucket.

    Let ``H`` be the ``M x M`` matrix whose entry ``H[i, j]`` is the Key-Rate DV01
    (in USD per bp per $1 face value) of the on-the-run US Treasury at key tenor ``j``
    with respect to key-rate bucket ``i``. Solving:

        ``H @ w = -k_portfolio``

    yields exact US Treasury face notionals ``w`` (negative = short UST, positive = long UST)
    such that ``k_portfolio + H @ w == 0`` across all buckets (2Y, 5Y, 10Y, 30Y).
    """
    settle = settlement_date or curve.as_of_date
    sorted_tenors = tuple(sorted(float(t) for t in key_tenors))
    m = len(sorted_tenors)

    # Precompute shifted curves once if caller didn't pass them
    if precomputed_parallel_curves is None:
        precomputed_parallel_curves = (
            curve.parallel_shift(+bump_bps),
            curve.parallel_shift(-bump_bps),
        )
    if precomputed_kr_curves is None:
        precomputed_kr_curves = {
            t: (
                curve.key_rate_shift(t, +bump_bps, key_tenors=sorted_tenors),
                curve.key_rate_shift(t, -bump_bps, key_tenors=sorted_tenors),
            )
            for t in sorted_tenors
        }

    k_port_vec = np.array([float(portfolio_krdv01[t]) for t in sorted_tenors], dtype=np.float64)

    ust_analytics: list[BondAnalytics] = []
    # Jacobian per $1 of face notional: rows = bucket i, cols = UST instrument j
    jacobian_per_1 = np.zeros((m, m), dtype=np.float64)
    ust_curve_dv01_per_1 = np.zeros(m, dtype=np.float64)

    for j, tenor in enumerate(sorted_tenors):
        par_y = float(curve.par_yield(tenor))
        ust_bond = make_par_treasury(
            tenor_years=tenor,
            par_yield=par_y,
            settlement_date=settle,
            bond_id=f"UST {int(tenor)}Y",
        )
        # Par Treasury has Z-spread == 0 by curve bootstrap construction
        ba = analyze_bond(
            ust_bond,
            curve,
            settlement_date=settle,
            z_spread_input=0.0,
            key_tenors=sorted_tenors,
            bump_bps=bump_bps,
            z_spread_compounding=z_spread_compounding,
            precomputed_parallel_curves=precomputed_parallel_curves,
            precomputed_kr_curves=precomputed_kr_curves,
        )
        ust_analytics.append(ba)
        for i, bucket_tenor in enumerate(sorted_tenors):
            jacobian_per_1[i, j] = ba.krdv01_per_100[bucket_tenor] / ust_bond.face_value
        ust_curve_dv01_per_1[j] = ba.curve_dv01_per_100 / ust_bond.face_value

    cond_num = float(np.linalg.cond(jacobian_per_1))
    hedge_notionals_vec = np.linalg.solve(jacobian_per_1, -k_port_vec)
    hedge_kr_vec = jacobian_per_1 @ hedge_notionals_vec
    residual_kr_vec = k_port_vec + hedge_kr_vec

    hedge_curve_dv01 = float(np.dot(ust_curve_dv01_per_1, hedge_notionals_vec))
    port_curve_dv01_val = (
        float(portfolio_curve_dv01) if portfolio_curve_dv01 is not None else float(np.sum(k_port_vec))
    )
    net_curve_dv01 = port_curve_dv01_val + hedge_curve_dv01

    labels = [f"{int(t)}Y" for t in sorted_tenors]
    jacobian_df = pd.DataFrame(
        jacobian_per_1 * 1_000_000.0,
        index=[f"KR_{lbl}" for lbl in labels],
        columns=[f"UST_{lbl}" for lbl in labels],
    )

    rows: list[dict[str, object]] = []
    for idx, tenor in enumerate(sorted_tenors):
        ba = ust_analytics[idx]
        notional_usd = float(hedge_notionals_vec[idx])
        if abs(notional_usd) < 1e-2:
            direction = "FLAT"
        elif notional_usd < 0:
            direction = "SHORT"
        else:
            direction = "LONG"

        rows.append(
            {
                "bucket": f"{int(tenor)}Y",
                "tenor_years": tenor,
                "hedge_instrument": ba.bond.bond_id,
                "ust_coupon_pct": ba.bond.coupon_rate * 100.0,
                "ust_par_yield_pct": ba.benchmark_par_yield * 100.0,
                "ust_mod_dur": ba.modified_duration,
                "ust_dv01_per_mm": ba.curve_dv01_per_100 * 10_000.0,  # per $1M face
                "portfolio_krdv01": float(k_port_vec[idx]),
                "direction": direction,
                "hedge_notional_usd": notional_usd,
                "hedge_notional_mm": notional_usd / 1_000_000.0,
                "hedge_krdv01_offset": float(hedge_kr_vec[idx]),
                "residual_krdv01": float(residual_kr_vec[idx]),
            }
        )

    hedge_table = pd.DataFrame(rows)

    return TreasuryHedgeResult(
        as_of_date=settle,
        key_tenors=sorted_tenors,
        hedge_table=hedge_table,
        jacobian_per_mm=jacobian_df,
        hedge_notionals_usd={
            t: float(hedge_notionals_vec[i]) for i, t in enumerate(sorted_tenors)
        },
        portfolio_krdv01={t: float(k_port_vec[i]) for i, t in enumerate(sorted_tenors)},
        hedge_krdv01={t: float(hedge_kr_vec[i]) for i, t in enumerate(sorted_tenors)},
        residual_krdv01={t: float(residual_kr_vec[i]) for i, t in enumerate(sorted_tenors)},
        portfolio_curve_dv01=port_curve_dv01_val,
        hedge_curve_dv01=hedge_curve_dv01,
        net_curve_dv01=net_curve_dv01,
        total_gross_hedge_notional_usd=float(np.sum(np.abs(hedge_notionals_vec))),
        total_net_hedge_notional_usd=float(np.sum(hedge_notionals_vec)),
        condition_number=cond_num,
    )
