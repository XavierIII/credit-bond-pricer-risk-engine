"""Desk-grade terminal report formatting, CSV/JSON exports, and optional risk charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from credit_pricer.curve import TreasuryYieldCurve
from credit_pricer.portfolio import PortfolioRiskReport


def _fmt_money(val: float, decimals: int = 0) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}${abs(val):,.{decimals}f}"


def _fmt_signed_money(val: float, decimals: int = 2) -> str:
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return f"{sign}${abs(val):,.{decimals}f}"


def format_desk_report(
    report: PortfolioRiskReport,
    curve: TreasuryYieldCurve,
) -> str:
    """Render an institutional fixed-income credit risk & US Treasury hedge report."""
    lines: list[str] = []
    sep = "=" * 118
    sub = "-" * 118

    lines.append(sep)
    lines.append(
        f"CREDIT BOND PRICER & US TREASURY KEY-RATE RISK ENGINE  |  "
        f"Curve Date: {report.as_of_date.isoformat()} ({curve.source})  |  "
        f"Settle: {report.settlement_date.isoformat()}"
    )
    lines.append(sep)

    lines.append("\n[1] US TREASURY PAR YIELD CURVE & BOOTSTRAPPED SPOT ZERO CURVE")
    lines.append(sub)
    lines.append(
        f"{'Tenor':>8} | {'Par Yield (%)':>14} | {'Zero Semi (%)':>14} | "
        f"{'Zero Ann (%)':>13} | {'Discount Factor':>16}"
    )
    lines.append(sub)
    curve_df = curve.summary_table()
    for _, r in curve_df.iterrows():
        t = r["tenor_years"]
        label = f"{int(round(t * 12))}M" if t < 1.0 else f"{t:g}Y"
        lines.append(
            f"{label:>8} | {r['par_yield_pct']:>13.3f}% | {r['zero_semi_pct']:>13.3f}% | "
            f"{r['zero_annual_pct']:>12.3f}% | {r['discount_factor']:>16.6f}"
        )

    lines.append("\n[2] IG / HY CORPORATE BOND VALUATION & RISK BLOTTER")
    lines.append(sub)
    lines.append(
        f"{'Bond ID':<16} {'Tier':<4} {'Rtg':<4} {'Notional':>11} {'Clean':>7} "
        f"{'Dirty':>7} {'YTM%':>6} {'G-Spd':>7} {'Z-Spd':>7} {'ModD':>6} "
        f"{'Conv':>6} {'DV01 ($)':>10} {'CS01 ($)':>10}"
    )
    lines.append(sub)
    pos_df = report.positions_dataframe()
    for _, r in pos_df.iterrows():
        lines.append(
            f"{r['bond_id']:<16} {r['tier']:<4} {r['rating']:<4} "
            f"{_fmt_money(r['notional']):>11} {r['clean_px']:>7.3f} {r['dirty_px']:>7.3f} "
            f"{r['ytm_pct']:>6.2f} {r['g_spread_bps']:>6.1f}b {r['z_spread_bps']:>6.1f}b "
            f"{r['mod_dur']:>6.2f} {r['convexity']:>6.1f} "
            f"{_fmt_money(r['dv01'], 2):>10} {_fmt_money(r['cs01'], 2):>10}"
        )
    lines.append(sub)
    lines.append(
        f"{'PORTFOLIO TOTAL':<26} {_fmt_money(report.total_notional):>11} "
        f"{'MV: ' + _fmt_money(report.total_market_value):>15} "
        f"{report.weighted_avg_ytm * 100:>6.2f} "
        f"{report.weighted_avg_g_spread_bps:>6.1f}b "
        f"{report.weighted_avg_z_spread_bps:>6.1f}b "
        f"{report.weighted_avg_mod_duration:>6.2f} "
        f"{report.weighted_avg_convexity:>6.1f} "
        f"{_fmt_money(report.total_curve_dv01, 2):>10} "
        f"{_fmt_money(report.total_cs01, 2):>10}"
    )

    lines.append("\n[3] CREDIT TIER SUMMARY (IG vs HY)")
    lines.append(sub)
    tier_df = report.tier_breakdown_dataframe()
    lines.append(
        f"{'Tier':<6} {'Count':>5} {'Notional':>14} {'Market Value':>15} "
        f"{'WAvg YTM':>9} {'WAvg Z-Spd':>11} {'WAvg ModD':>10} "
        f"{'Total DV01':>12} {'Total CS01':>12}"
    )
    lines.append(sub)
    for _, r in tier_df.iterrows():
        lines.append(
            f"{r['tier']:<6} {int(r['bond_count']):>5} "
            f"{_fmt_money(r['notional']):>14} {_fmt_money(r['market_value']):>15} "
            f"{r['wavg_ytm_pct']:>8.2f}% {r['wavg_z_spread_bps']:>9.1f}bp "
            f"{r['wavg_mod_dur']:>10.2f} "
            f"{_fmt_money(r['total_dv01'], 2):>12} {_fmt_money(r['total_cs01'], 2):>12}"
        )

    lines.append("\n[4] PORTFOLIO KEY-RATE DV01 BUCKETS & EXACT US TREASURY HEDGE TICKET (2Y / 5Y / 10Y / 30Y)")
    lines.append(sub)
    lines.append(
        f"{'Bucket':<7} {'Benchmark':<9} {'UST Cpn':>8} {'UST ModD':>9} "
        f"{'UST DV01/1MM':>13} {'Port KRDV01':>13} {'Exact UST Hedge ($)':>21} "
        f"{'Residual DV01':>14}"
    )
    lines.append(sub)
    for h in report.hedge_allocations:
        action = "SELL" if h.exact_hedge_notional < 0 else "BUY "
        lines.append(
            f"{f'{h.tenor_years:g}Y':<7} {h.benchmark_label:<9} "
            f"{h.par_coupon * 100:>7.3f}% {h.ust_modified_duration:>9.3f} "
            f"{_fmt_money(h.ust_dv01_per_1mm, 2):>13} "
            f"{_fmt_signed_money(h.portfolio_bucket_dv01, 2):>13} "
            f"{action + ' ' + _fmt_money(abs(h.exact_hedge_notional), 0):>21} "
            f"{_fmt_signed_money(h.post_hedge_residual_dv01, 4):>14}"
        )
    lines.append(sub)
    lines.append(
        f"Sum of Bucket KRDV01: {_fmt_signed_money(report.sum_bucket_dv01, 2)}  |  "
        f"Parallel Curve DV01: {_fmt_signed_money(report.total_curve_dv01, 2)}  |  "
        f"Total UST Hedge Notional: {_fmt_signed_money(report.total_hedge_notional, 0)}  |  "
        f"Post-Hedge Parallel DV01: {_fmt_signed_money(report.post_hedge_parallel_dv01, 4)}"
    )

    lines.append("\n[5] FULL NONLINEAR REPRICING HEDGE VERIFICATION (CORPORATE BOOK + EXACT UST HEDGE)")
    lines.append(sub)
    lines.append(
        f"{'Shock Scenario':<44} {'Unhedged P&L':>16} {'UST Hedge P&L':>16} "
        f"{'Net Hedged P&L':>16} {'Effectiveness':>14}"
    )
    lines.append(sub)
    for s in report.stress_scenarios:
        lines.append(
            f"{s.scenario_name:<44} "
            f"{_fmt_signed_money(s.unhedged_pnl, 2):>16} "
            f"{_fmt_signed_money(s.hedge_pnl, 2):>16} "
            f"{_fmt_signed_money(s.net_hedged_pnl, 2):>16} "
            f"{s.hedge_effectiveness_pct:>13.2f}%"
        )
    lines.append(sep)
    return "\n".join(lines)


def export_report_artifacts(
    report: PortfolioRiskReport,
    curve: TreasuryYieldCurve,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write CSV and JSON risk outputs to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    curve_path = out / "ust_curve_bootstrapped.csv"
    pos_path = out / "portfolio_bond_risk.csv"
    hedge_path = out / "ust_hedge_ticket.csv"
    stress_path = out / "hedge_stress_verification.csv"
    summary_path = out / "risk_summary.json"

    curve.summary_table().to_csv(curve_path, index=False)
    report.positions_dataframe().to_csv(pos_path, index=False)
    report.hedge_ticket_dataframe().to_csv(hedge_path, index=False)
    report.stress_dataframe().to_csv(stress_path, index=False)

    summary_payload = {
        "as_of_date": report.as_of_date.isoformat(),
        "settlement_date": report.settlement_date.isoformat(),
        "curve_source": curve.source,
        "total_notional": report.total_notional,
        "total_market_value": report.total_market_value,
        "weighted_avg_ytm_pct": report.weighted_avg_ytm * 100.0,
        "weighted_avg_g_spread_bps": report.weighted_avg_g_spread_bps,
        "weighted_avg_z_spread_bps": report.weighted_avg_z_spread_bps,
        "weighted_avg_mod_duration": report.weighted_avg_mod_duration,
        "weighted_avg_convexity": report.weighted_avg_convexity,
        "total_curve_dv01": report.total_curve_dv01,
        "total_cs01": report.total_cs01,
        "bucket_dv01": {f"{k:g}Y": v for k, v in report.bucket_dv01.items()},
        "exact_ust_hedge_notionals": {
            f"{h.tenor_years:g}Y": h.exact_hedge_notional for h in report.hedge_allocations
        },
        "post_hedge_parallel_dv01": report.post_hedge_parallel_dv01,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    paths["curve_csv"] = curve_path
    paths["positions_csv"] = pos_path
    paths["hedge_csv"] = hedge_path
    paths["stress_csv"] = stress_path
    paths["summary_json"] = summary_path
    return paths


def save_risk_dashboard_chart(
    report: PortfolioRiskReport,
    curve: TreasuryYieldCurve,
    chart_path: str | Path,
) -> Optional[Path]:
    """Generate a 3-panel institutional desk chart (Curve, Bucket DV01, UST Hedge Notionals)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    out_path = Path(chart_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")

    ax = axes[0]
    ax.set_facecolor("#1e293b")
    t_grid = np.linspace(0.25, 30.0, 200)
    par_y = np.asarray(curve.par_yield(t_grid, method="pchip")) * 100.0
    zero_y = np.asarray(curve.zero_rate(t_grid, compounding="semi_annual")) * 100.0
    ax.plot(t_grid, par_y, color="#38bdf8", lw=2.2, label="UST Par Yield (FRED)")
    ax.plot(t_grid, zero_y, color="#f59e0b", lw=2.0, ls="--", label="Bootstrapped Spot Zero")
    ax.scatter(
        curve.observed_tenors,
        curve.observed_par_yields * 100.0,
        color="#e0f2fe",
        s=22,
        zorder=5,
    )
    ax.set_title("US Treasury Par vs Zero Curve", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlabel("Maturity (Years)", color="#cbd5e1")
    ax.set_ylabel("Yield (%)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(color="#334155", alpha=0.5, ls=":")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    ax = axes[1]
    ax.set_facecolor("#1e293b")
    labels = [f"{h.tenor_years:g}Y" for h in report.hedge_allocations]
    x = np.arange(len(labels))
    port_kr = [h.portfolio_bucket_dv01 for h in report.hedge_allocations]
    hedge_kr = [h.hedge_bucket_dv01 for h in report.hedge_allocations]
    w = 0.36
    ax.bar(x - w / 2, port_kr, width=w, color="#22c55e", label="Credit Book KRDV01")
    ax.bar(x + w / 2, hedge_kr, width=w, color="#ef4444", label="UST Hedge Offset")
    ax.axhline(0.0, color="#94a3b8", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#cbd5e1")
    ax.set_title("Key-Rate DV01 Neutralization ($/bp)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("DV01 ($ per 1bp)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(axis="y", color="#334155", alpha=0.5, ls=":")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    ax = axes[2]
    ax.set_facecolor("#1e293b")
    notionals_mm = [h.exact_hedge_notional / 1e6 for h in report.hedge_allocations]
    colors = ["#f97316" if n < 0 else "#38bdf8" for n in notionals_mm]
    bars = ax.bar(x, notionals_mm, color=colors, width=0.52)
    ax.axhline(0.0, color="#94a3b8", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"UST {lbl}" for lbl in labels], color="#cbd5e1")
    ax.set_title("Exact US Treasury Hedge Ticket ($MM)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Par Notional ($MM, - = Short)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(axis="y", color="#334155", alpha=0.5, ls=":")
    for bar, val in zip(bars, notionals_mm):
        y_pos = val - 0.8 if val < 0 else val + 0.4
        va = "top" if val < 0 else "bottom"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{val:+.2f}M",
            ha="center",
            va=va,
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"Credit Bond Risk & Key-Rate Hedge Dashboard  |  As-Of {report.as_of_date.isoformat()}",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
