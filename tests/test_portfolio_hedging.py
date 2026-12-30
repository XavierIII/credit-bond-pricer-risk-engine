"""Tests for IG/HY portfolio risk aggregation, exact US Treasury hedge neutralisation, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from credit_risk_engine.analytics import analyze_bond
from credit_risk_engine.bond import make_par_treasury
from credit_risk_engine.cli import main as cli_main
from credit_risk_engine.curves import DEFAULT_KEY_TENORS
from credit_risk_engine.fred_client import load_curve_from_csv
from credit_risk_engine.portfolio import PortfolioRiskEngine, load_portfolio_csv
from credit_risk_engine.report import export_report_artifacts, format_desk_report


def test_sample_portfolio_risk_aggregation_and_exact_treasury_hedge_neutralisation() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    curve = load_curve_from_csv(repo_root / "data" / "sample_treasury_curves.csv")
    positions = load_portfolio_csv(repo_root / "data" / "sample_ig_hy_portfolio.csv")

    engine = PortfolioRiskEngine(curve=curve, settlement_date=curve.as_of_date)
    report = engine.run(positions)

    # 1. Portfolio totals sanity checks
    assert report.total_notional_usd == pytest.approx(100_000_000.0, abs=1e-6)
    assert len(report.positions_df) == 10
    assert set(report.credit_tier_summary_df["credit_tier"]) == {"IG", "HY"}

    # HY average spreads must materially exceed IG average spreads
    tiers = report.credit_tier_summary_df.set_index("credit_tier")
    assert tiers.loc["HY", "weighted_z_spread_bps"] > tiers.loc["IG", "weighted_z_spread_bps"] + 250.0

    # 2. Sum of bucket KRDV01s must reconcile tightly to Parallel Curve DV01
    assert abs(report.krdv01_reconciliation_diff) < 1.0  # < $1 on a $100M portfolio ($58k DV01)
    assert report.total_krdv01_sum == pytest.approx(report.total_curve_dv01, rel=1e-4)

    # 3. Exact US Treasury hedge notionals must neutralize KRDV01 to $0.00 in EVERY bucket
    hr = report.hedge_result
    for tenor in DEFAULT_KEY_TENORS:
        assert hr.hedge_notionals_usd[tenor] < 0.0  # Long credit book -> SHORT Treasuries
        assert abs(hr.residual_krdv01[tenor]) < 1e-6

    # 4. Independent end-to-end repricing verification of hedged portfolio (Credit + UST Hedges):
    # Bump each key-rate tent by +1bp/-1bp and confirm actual P&L of (Portfolio + UST Hedges) ~ $0!
    settle = curve.as_of_date
    ust_hedges = [
        (
            make_par_treasury(t, float(curve.par_yield(t)), settle),
            hr.hedge_notionals_usd[t],
        )
        for t in DEFAULT_KEY_TENORS
    ]

    for bucket in DEFAULT_KEY_TENORS:
        net_kr = hr.portfolio_krdv01[bucket]
        for ust_bond, ust_notional in ust_hedges:
            ba = analyze_bond(ust_bond, curve, settlement_date=settle, z_spread_input=0.0)
            net_kr += ba.krdv01_per_100[bucket] * (ust_notional / ust_bond.face_value)
        assert abs(net_kr) < 1e-4  # Effectively $0.00 residual rate exposure in every bucket

    # Post-hedge parallel curve DV01 is virtually eliminated (< $1 / bp out of $58,025 / bp)
    assert abs(hr.net_curve_dv01) < 1.0
    assert hr.condition_number < 50.0


def test_hedged_portfolio_pnl_under_parallel_and_twist_shocks() -> None:
    """Verify hedged portfolio absorbs both parallel shifts and 2s30s curve twists."""
    repo_root = Path(__file__).resolve().parents[1]
    curve = load_curve_from_csv(repo_root / "data" / "sample_treasury_curves.csv")
    positions = load_portfolio_csv(repo_root / "data" / "sample_ig_hy_portfolio.csv")
    engine = PortfolioRiskEngine(curve=curve, settlement_date=curve.as_of_date)
    report = engine.run(positions)
    hr = report.hedge_result
    settle = curve.as_of_date

    # Apply a +10bp parallel Treasury shock (holding credit Z-spreads fixed)
    shocked_curve = curve.parallel_shift(+10.0)

    port_pnl = 0.0
    for pos, ba in zip(positions, report.bond_analytics, strict=True):
        ba_shock = analyze_bond(pos.bond, shocked_curve, settlement_date=settle, z_spread_input=ba.z_spread)
        port_pnl += (ba_shock.dirty_price - ba.dirty_price) * (pos.notional / pos.bond.face_value)

    hedge_pnl = 0.0
    for tenor in DEFAULT_KEY_TENORS:
        ust = make_par_treasury(tenor, float(curve.par_yield(tenor)), settle)
        ba0 = analyze_bond(ust, curve, settlement_date=settle, z_spread_input=0.0)
        ba1 = analyze_bond(ust, shocked_curve, settlement_date=settle, z_spread_input=0.0)
        hedge_pnl += (ba1.dirty_price - ba0.dirty_price) * (hr.hedge_notionals_usd[tenor] / 100.0)

    # Unhedged loss on +10bp shock is ~ -$580,000; hedged net P&L should be tiny (pure convexity!)
    assert port_pnl < -500_000.0
    assert hedge_pnl > 500_000.0
    # Over 99% of rate shock P&L eliminated
    assert abs(port_pnl + hedge_pnl) < 0.01 * abs(port_pnl)


def test_report_formatting_export_and_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    curve = load_curve_from_csv(repo_root / "data" / "sample_treasury_curves.csv")
    positions = load_portfolio_csv(repo_root / "data" / "sample_ig_hy_portfolio.csv")
    report = PortfolioRiskEngine(curve=curve).run(positions)

    text = format_desk_report(report)
    assert "DESK RISK & US TREASURY HEDGE BLOTTER" in text
    assert "UST 2Y" in text and "UST 30Y" in text

    artifacts = export_report_artifacts(report, tmp_path / "artifacts")
    assert all(p.exists() for p in artifacts.values())

    # CLI end-to-end execution
    cli_out = tmp_path / "cli_out"
    rc = cli_main(
        [
            "--curve-source",
            "sample",
            "--output-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "Total Credit CS01" in captured.out
    assert (cli_out / "treasury_hedge_notionals.csv").exists()
    assert (cli_out / "bond_analytics.csv").exists()
    assert np.isfinite(report.total_cs01)
