"""Formatted desk-ready risk blotter and CSV/Markdown report export."""

from __future__ import annotations

from pathlib import Path

from credit_risk_engine.portfolio import PortfolioRiskReport


def format_desk_report(report: PortfolioRiskReport) -> str:
    """Render an institutional fixed-income credit desk risk & Treasury hedge report."""
    hr = report.hedge_result
    lines: list[str] = []

    lines.append("=" * 108)
    lines.append("CREDIT BOND PRICER & RISK ENGINE — DESK RISK & US TREASURY HEDGE BLOTTER")
    lines.append("=" * 108)
    lines.append(f"Valuation Date : {report.as_of_date.isoformat()}")
    lines.append(f"UST Curve      : {report.curve.source}")
    lines.append(
        "Key Tenors     : " + ", ".join(f"{int(t)}Y ({report.curve.par_yield(t)*100:.2f}%)" for t in report.key_tenors)
    )
    lines.append("")

    # 1. Portfolio Headline Summary
    lines.append("1. PORTFOLIO HEADLINE METRICS")
    lines.append("-" * 108)
    lines.append(f"  Total Face Notional      : ${report.total_notional_usd:>15,.2f}")
    lines.append(f"  Total Dirty Market Value : ${report.total_market_value_usd:>15,.2f}")
    lines.append(f"  MV-Weighted YTM          : {report.weighted_ytm_pct:>15.3f}%")
    lines.append(f"  MV-Weighted G-Spread     : {report.weighted_g_spread_bps:>15.1f} bps")
    lines.append(f"  MV-Weighted Z-Spread     : {report.weighted_z_spread_bps:>15.1f} bps")
    lines.append(f"  Portfolio Mod. Duration  : {report.portfolio_mod_duration:>15.3f} yrs")
    lines.append(f"  Portfolio Convexity      : {report.portfolio_convexity:>15.2f}")
    lines.append(f"  Total Yield DV01         : ${report.total_yield_dv01:>15,.2f} / bp")
    lines.append(f"  Total Curve Parallel DV01: ${report.total_curve_dv01:>15,.2f} / bp")
    lines.append(f"  Sum of Bucket KRDV01s    : ${report.total_krdv01_sum:>15,.2f} / bp  (Recon diff: ${report.krdv01_reconciliation_diff:+.2f})")
    lines.append(f"  Total Credit CS01        : ${report.total_cs01:>15,.2f} / bp")
    lines.append("")

    # 2. Bond-Level Pricing & Risk Blotter
    lines.append("2. BOND-LEVEL PRICING & RISK ANALYTICS")
    lines.append("-" * 108)
    header = (
        f"{'Bond ID':<18} {'Tier':<4} {'Rtg':<4} {'Notional($M)':>12} {'Clean':>7} "
        f"{'YTM%':>6} {'G-Spd':>6} {'Z-Spd':>6} {'ModD':>5} {'Conv':>6} "
        f"{'DV01($)':>9} {'CS01($)':>9}"
    )
    lines.append(header)
    lines.append("-" * 108)
    for _, r in report.positions_df.iterrows():
        lines.append(
            f"{str(r['bond_id']):<18} {str(r['credit_tier']):<4} {str(r['rating']):<4} "
            f"{r['notional_usd']/1e6:>12.2f} {r['clean_price']:>7.3f} "
            f"{r['ytm_pct']:>6.2f} {r['g_spread_bps']:>6.1f} {r['z_spread_bps']:>6.1f} "
            f"{r['mod_dur']:>5.2f} {r['convexity']:>6.1f} "
            f"{r['dv01_usd']:>9,.0f} {r['cs01_usd']:>9,.0f}"
        )
    lines.append("")

    # 3. IG vs HY Credit Tier Breakdown
    lines.append("3. CREDIT TIER ATTRIBUTION (IG vs HY)")
    lines.append("-" * 108)
    tier_hdr = (
        f"{'Tier':<6} {'#':>3} {'Notional($M)':>12} {'MV($M)':>10} {'Wt%':>6} "
        f"{'YTM%':>6} {'G-Spd':>7} {'Z-Spd':>7} {'ModD':>6} {'DV01($)':>10} {'CS01($)':>10}"
    )
    lines.append(tier_hdr)
    lines.append("-" * 108)
    for _, r in report.credit_tier_summary_df.iterrows():
        lines.append(
            f"{str(r['credit_tier']):<6} {int(r['count']):>3d} {r['notional_usd']/1e6:>12.2f} "
            f"{r['market_value_usd']/1e6:>10.2f} {r['mv_weight_pct']:>6.1f} "
            f"{r['weighted_ytm_pct']:>6.2f} {r['weighted_g_spread_bps']:>7.1f} "
            f"{r['weighted_z_spread_bps']:>7.1f} {r['weighted_mod_dur']:>6.2f} "
            f"{r['dv01_usd']:>10,.0f} {r['cs01_usd']:>10,.0f}"
        )
    lines.append("")

    # 4. Exact US Treasury Key-Rate Hedge Blotter
    lines.append("4. BUCKETED KEY-RATE RISK & EXACT US TREASURY HEDGE NOTIONALS (2Y / 5Y / 10Y / 30Y)")
    lines.append("-" * 108)
    hedge_hdr = (
        f"{'Bucket':<7} {'Benchmark':<10} {'ParYld%':>7} {'UST DV01/$M':>11} "
        f"{'Port KRDV01':>12} {'Action':<6} {'Hedge Notional($)':>18} "
        f"{'Hedge Offset':>13} {'Residual':>10}"
    )
    lines.append(hedge_hdr)
    lines.append("-" * 108)
    for _, r in hr.hedge_table.iterrows():
        lines.append(
            f"{str(r['bucket']):<7} {str(r['hedge_instrument']):<10} {r['ust_par_yield_pct']:>7.3f} "
            f"{r['ust_dv01_per_mm']:>11,.1f} {r['portfolio_krdv01']:>12,.2f} "
            f"{str(r['direction']):<6} {r['hedge_notional_usd']:>18,.2f} "
            f"{r['hedge_krdv01_offset']:>13,.2f} {r['residual_krdv01']:>10.4f}"
        )
    lines.append("-" * 108)
    lines.append(
        f"  Total Net UST Hedge Notional : ${hr.total_net_hedge_notional_usd:>15,.2f} "
        f"(Gross: ${hr.total_gross_hedge_notional_usd:,.2f})"
    )
    lines.append(
        f"  Post-Hedge Net Curve DV01    : ${hr.net_curve_dv01:>15,.4f} / bp "
        f"(Pre-Hedge: ${hr.portfolio_curve_dv01:,.2f} / bp)"
    )
    lines.append(
        f"  Post-Hedge Retained CS01     : ${report.total_cs01:>15,.2f} / bp "
        f"(100% pure credit spread exposure preserved)"
    )
    lines.append(f"  Hedge Jacobian Cond. Number  : {hr.condition_number:>15.2f}")
    lines.append("=" * 108)
    return "\n".join(lines)


def export_report_artifacts(report: PortfolioRiskReport, output_dir: str | Path) -> dict[str, Path]:
    """Export all desk report tables (CSV) and formatted text blotter to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    paths["positions"] = out / "bond_analytics.csv"
    paths["buckets"] = out / "bucket_risk_summary.csv"
    paths["credit_tiers"] = out / "credit_tier_summary.csv"
    paths["sectors"] = out / "sector_summary.csv"
    paths["hedges"] = out / "treasury_hedge_notionals.csv"
    paths["jacobian"] = out / "treasury_hedge_jacobian.csv"
    paths["blotter"] = out / "desk_risk_blotter.txt"

    report.positions_df.to_csv(paths["positions"], index=False)
    report.bucket_summary_df.to_csv(paths["buckets"], index=False)
    report.credit_tier_summary_df.to_csv(paths["credit_tiers"], index=False)
    report.sector_summary_df.to_csv(paths["sectors"], index=False)
    report.hedge_result.hedge_table.to_csv(paths["hedges"], index=False)
    report.hedge_result.jacobian_per_mm.to_csv(paths["jacobian"])
    paths["blotter"].write_text(format_desk_report(report) + "\n", encoding="utf-8")

    return paths
