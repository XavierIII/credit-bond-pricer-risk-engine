"""Credit bond portfolio risk aggregation, bucket attribution, and Treasury hedge generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk_engine.analytics import BondAnalytics, ZSpreadCompounding, analyze_bond
from credit_risk_engine.bond import FixedRateBond, infer_credit_tier
from credit_risk_engine.conventions import DayCountConvention
from credit_risk_engine.curves import DEFAULT_KEY_TENORS, TreasuryCurve
from credit_risk_engine.hedging import TreasuryHedgeResult, compute_treasury_hedges


@dataclass(frozen=True)
class PortfolioPosition:
    """Single corporate bond holding in a credit portfolio.

    Provide exactly one market quote: ``clean_price``, ``ytm`` (decimal), or ``z_spread`` (decimal).
    ``notional`` is USD face value (positive for long, negative for short).
    """

    bond: FixedRateBond
    notional: float
    clean_price: float | None = None
    ytm: float | None = None
    z_spread: float | None = None

    def __post_init__(self) -> None:
        quotes = sum(x is not None for x in (self.clean_price, self.ytm, self.z_spread))
        if quotes != 1:
            raise ValueError(
                f"Position {self.bond.bond_id}: provide exactly one of clean_price, ytm, or z_spread."
            )


@dataclass(frozen=True)
class PortfolioRiskReport:
    """Complete risk & hedging report for an IG/HY corporate credit portfolio."""

    as_of_date: date
    curve: TreasuryCurve
    key_tenors: tuple[float, ...]
    bond_analytics: tuple[BondAnalytics, ...]
    positions_df: pd.DataFrame
    bucket_summary_df: pd.DataFrame
    credit_tier_summary_df: pd.DataFrame
    sector_summary_df: pd.DataFrame
    hedge_result: TreasuryHedgeResult
    total_notional_usd: float
    total_market_value_usd: float
    weighted_ytm_pct: float
    weighted_g_spread_bps: float
    weighted_z_spread_bps: float
    portfolio_mod_duration: float
    portfolio_convexity: float
    total_yield_dv01: float
    total_curve_dv01: float
    total_cs01: float
    total_krdv01_sum: float
    krdv01_reconciliation_diff: float


class PortfolioRiskEngine:
    """Prices an IG/HY credit bond portfolio, aggregates bucket risk, and computes UST hedges."""

    def __init__(
        self,
        curve: TreasuryCurve,
        settlement_date: date | None = None,
        key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
        bump_bps: float = 1.0,
        z_spread_compounding: ZSpreadCompounding = "annual",
    ) -> None:
        self.curve = curve
        self.settlement_date = settlement_date or curve.as_of_date
        self.key_tenors = tuple(sorted(float(t) for t in key_tenors))
        self.bump_bps = bump_bps
        self.z_spread_compounding = z_spread_compounding

    def run(self, positions: Sequence[PortfolioPosition]) -> PortfolioRiskReport:
        """Compute bond-level analytics, portfolio risk aggregation, and exact UST hedges."""
        if not positions:
            raise ValueError("Portfolio must contain at least one position.")

        # Precompute parallel and key-rate shifted curves once for the entire portfolio
        parallel_curves = (
            self.curve.parallel_shift(+self.bump_bps),
            self.curve.parallel_shift(-self.bump_bps),
        )
        kr_curves = {
            t: (
                self.curve.key_rate_shift(t, +self.bump_bps, key_tenors=self.key_tenors),
                self.curve.key_rate_shift(t, -self.bump_bps, key_tenors=self.key_tenors),
            )
            for t in self.key_tenors
        }

        analytics_list: list[BondAnalytics] = []
        rows: list[dict[str, object]] = []
        port_krdv01: dict[float, float] = {t: 0.0 for t in self.key_tenors}

        for pos in positions:
            ba = analyze_bond(
                pos.bond,
                self.curve,
                settlement_date=self.settlement_date,
                clean_price=pos.clean_price,
                ytm=pos.ytm,
                z_spread_input=pos.z_spread,
                key_tenors=self.key_tenors,
                bump_bps=self.bump_bps,
                z_spread_compounding=self.z_spread_compounding,
                precomputed_parallel_curves=parallel_curves,
                precomputed_kr_curves=kr_curves,
            )
            analytics_list.append(ba)
            scaled = ba.scale_to_notional(pos.notional)

            for t in self.key_tenors:
                port_krdv01[t] += scaled[f"krdv01_{int(t)}y"]

            row: dict[str, object] = {
                "bond_id": pos.bond.bond_id,
                "issuer": pos.bond.issuer,
                "sector": pos.bond.sector,
                "rating": pos.bond.rating,
                "credit_tier": pos.bond.credit_tier,
                "coupon_pct": pos.bond.coupon_rate * 100.0,
                "maturity_date": pos.bond.maturity_date.isoformat(),
                "ttm_years": ba.time_to_maturity,
                "notional_usd": pos.notional,
                "clean_price": ba.clean_price,
                "accrued_interest": ba.accrued_interest,
                "dirty_price": ba.dirty_price,
                "market_value_usd": scaled["market_value"],
                "ytm_pct": ba.ytm * 100.0,
                "g_spread_bps": ba.g_spread_bps,
                "z_spread_bps": ba.z_spread_bps,
                "mac_dur": ba.macaulay_duration,
                "mod_dur": ba.modified_duration,
                "convexity": ba.convexity,
                "dv01_usd": scaled["dv01"],
                "curve_dv01_usd": scaled["curve_dv01"],
                "cs01_usd": scaled["cs01"],
            }
            for t in self.key_tenors:
                row[f"krdv01_{int(t)}y_usd"] = scaled[f"krdv01_{int(t)}y"]
            rows.append(row)

        positions_df = pd.DataFrame(rows)

        total_notional = float(positions_df["notional_usd"].sum())
        total_mv = float(positions_df["market_value_usd"].sum())
        mv_weights = (
            positions_df["market_value_usd"].to_numpy(dtype=np.float64) / total_mv
            if abs(total_mv) > 1e-9
            else np.zeros(len(positions_df), dtype=np.float64)
        )

        weighted_ytm_pct = float(np.dot(mv_weights, positions_df["ytm_pct"].to_numpy()))
        weighted_g_bps = float(np.dot(mv_weights, positions_df["g_spread_bps"].to_numpy()))
        weighted_z_bps = float(np.dot(mv_weights, positions_df["z_spread_bps"].to_numpy()))
        port_mod_dur = float(np.dot(mv_weights, positions_df["mod_dur"].to_numpy()))
        port_conv = float(np.dot(mv_weights, positions_df["convexity"].to_numpy()))

        total_yield_dv01 = float(positions_df["dv01_usd"].sum())
        total_curve_dv01 = float(positions_df["curve_dv01_usd"].sum())
        total_cs01 = float(positions_df["cs01_usd"].sum())
        total_kr_sum = float(sum(port_krdv01.values()))
        kr_recon_diff = total_kr_sum - total_curve_dv01

        bucket_rows = []
        for t in self.key_tenors:
            val = port_krdv01[t]
            pct = (val / total_kr_sum * 100.0) if abs(total_kr_sum) > 1e-9 else 0.0
            bucket_rows.append(
                {
                    "bucket": f"{int(t)}Y",
                    "tenor_years": t,
                    "krdv01_usd": val,
                    "share_of_total_pct": pct,
                }
            )
        bucket_summary_df = pd.DataFrame(bucket_rows)

        credit_tier_summary_df = _aggregate_group(positions_df, "credit_tier", self.key_tenors)
        sector_summary_df = _aggregate_group(positions_df, "sector", self.key_tenors)

        hedge_result = compute_treasury_hedges(
            portfolio_krdv01=port_krdv01,
            curve=self.curve,
            settlement_date=self.settlement_date,
            key_tenors=self.key_tenors,
            bump_bps=self.bump_bps,
            z_spread_compounding=self.z_spread_compounding,
            precomputed_parallel_curves=parallel_curves,
            precomputed_kr_curves=kr_curves,
            portfolio_curve_dv01=total_curve_dv01,
        )

        return PortfolioRiskReport(
            as_of_date=self.settlement_date,
            curve=self.curve,
            key_tenors=self.key_tenors,
            bond_analytics=tuple(analytics_list),
            positions_df=positions_df,
            bucket_summary_df=bucket_summary_df,
            credit_tier_summary_df=credit_tier_summary_df,
            sector_summary_df=sector_summary_df,
            hedge_result=hedge_result,
            total_notional_usd=total_notional,
            total_market_value_usd=total_mv,
            weighted_ytm_pct=weighted_ytm_pct,
            weighted_g_spread_bps=weighted_g_bps,
            weighted_z_spread_bps=weighted_z_bps,
            portfolio_mod_duration=port_mod_dur,
            portfolio_convexity=port_conv,
            total_yield_dv01=total_yield_dv01,
            total_curve_dv01=total_curve_dv01,
            total_cs01=total_cs01,
            total_krdv01_sum=total_kr_sum,
            krdv01_reconciliation_diff=kr_recon_diff,
        )


def _aggregate_group(
    df: pd.DataFrame,
    group_col: str,
    key_tenors: Sequence[float],
) -> pd.DataFrame:
    """Aggregate market value, spreads, duration, DV01, CS01, and KRDV01 by a grouping column."""
    total_mv = float(df["market_value_usd"].sum())
    rows: list[dict[str, object]] = []
    for grp, gdf in df.groupby(group_col, sort=True):
        mv = float(gdf["market_value_usd"].sum())
        w = gdf["market_value_usd"].to_numpy(dtype=np.float64) / mv if abs(mv) > 1e-9 else np.zeros(len(gdf))
        row: dict[str, object] = {
            group_col: grp,
            "count": int(len(gdf)),
            "notional_usd": float(gdf["notional_usd"].sum()),
            "market_value_usd": mv,
            "mv_weight_pct": (mv / total_mv * 100.0) if abs(total_mv) > 1e-9 else 0.0,
            "weighted_ytm_pct": float(np.dot(w, gdf["ytm_pct"].to_numpy())),
            "weighted_g_spread_bps": float(np.dot(w, gdf["g_spread_bps"].to_numpy())),
            "weighted_z_spread_bps": float(np.dot(w, gdf["z_spread_bps"].to_numpy())),
            "weighted_mod_dur": float(np.dot(w, gdf["mod_dur"].to_numpy())),
            "dv01_usd": float(gdf["dv01_usd"].sum()),
            "curve_dv01_usd": float(gdf["curve_dv01_usd"].sum()),
            "cs01_usd": float(gdf["cs01_usd"].sum()),
        }
        for t in key_tenors:
            col = f"krdv01_{int(t)}y_usd"
            row[col] = float(gdf[col].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def load_portfolio_csv(csv_path: str | Path) -> list[PortfolioPosition]:
    """Load corporate bond portfolio positions from a CSV file.

    Required columns:
    - ``bond_id``, ``issuer``, ``coupon_pct`` (or ``coupon_rate``), ``maturity_date``, ``notional_usd``
    - Exactly one quote column populated per row: ``clean_price``, ``ytm_pct``, or ``z_spread_bps``

    Optional columns:
    - ``issue_date``, ``frequency`` (default 2), ``day_count`` (default ``30/360``),
      ``rating`` (default ``BBB``), ``credit_tier``, ``sector`` (default ``Corporate``).
    """
    path = Path(csv_path)
    df = pd.read_csv(path)
    positions: list[PortfolioPosition] = []

    for _, row in df.iterrows():
        if "coupon_pct" in df.columns and pd.notna(row["coupon_pct"]):
            coupon_rate = float(row["coupon_pct"]) / 100.0
        elif "coupon_rate" in df.columns and pd.notna(row["coupon_rate"]):
            coupon_rate = float(row["coupon_rate"])
        else:
            raise ValueError(f"Row {row.get('bond_id')} missing coupon_pct / coupon_rate.")

        issue_dt = (
            date.fromisoformat(str(row["issue_date"]))
            if "issue_date" in df.columns and pd.notna(row["issue_date"]) and str(row["issue_date"]).strip()
            else None
        )
        rating = str(row["rating"]).strip() if "rating" in df.columns and pd.notna(row["rating"]) else "BBB"
        tier_raw = (
            str(row["credit_tier"]).strip().upper()
            if "credit_tier" in df.columns and pd.notna(row["credit_tier"]) and str(row["credit_tier"]).strip()
            else infer_credit_tier(rating)
        )
        dc_raw = (
            str(row["day_count"])
            if "day_count" in df.columns and pd.notna(row["day_count"])
            else "30/360"
        )
        if "frequency" in df.columns and pd.notna(row["frequency"]):
            freq = int(row["frequency"])
        elif "freq" in df.columns and pd.notna(row["freq"]):
            freq = int(row["freq"])
        else:
            freq = 2
        sector = str(row["sector"]).strip() if "sector" in df.columns and pd.notna(row["sector"]) else "Corporate"

        if "notional_usd" in df.columns and pd.notna(row["notional_usd"]):
            notional_val = float(row["notional_usd"])
        elif "notional" in df.columns and pd.notna(row["notional"]):
            notional_val = float(row["notional"])
        else:
            raise ValueError(f"Row {row.get('bond_id')} missing notional_usd / notional.")

        bond = FixedRateBond(
            bond_id=str(row["bond_id"]).strip(),
            issuer=str(row["issuer"]).strip(),
            coupon_rate=coupon_rate,
            maturity_date=date.fromisoformat(str(row["maturity_date"]).strip()),
            issue_date=issue_dt,
            frequency=freq,
            face_value=100.0,
            day_count=DayCountConvention.from_str(dc_raw),
            rating=rating,
            credit_tier=tier_raw,  # type: ignore[arg-type]
            sector=sector,
        )

        cp = float(row["clean_price"]) if "clean_price" in df.columns and pd.notna(row["clean_price"]) else None
        ytm_val = float(row["ytm_pct"]) / 100.0 if "ytm_pct" in df.columns and pd.notna(row["ytm_pct"]) else None
        z_val = float(row["z_spread_bps"]) / 10_000.0 if "z_spread_bps" in df.columns and pd.notna(row["z_spread_bps"]) else None

        positions.append(
            PortfolioPosition(
                bond=bond,
                notional=notional_val,
                clean_price=cp,
                ytm=ytm_val,
                z_spread=z_val,
            )
        )

    return positions
