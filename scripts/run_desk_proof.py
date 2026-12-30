#!/usr/bin/env python3
"""Desk Proof Runner: Full Credit Bond Pricing, Bucket Risk & Exact US Treasury Hedge Ticket."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_pricer.curve import TreasuryYieldCurve
from credit_pricer.fred_client import FredTreasuryClient, load_par_curve_from_csv
from credit_pricer.portfolio import analyze_portfolio, load_portfolio_csv
from credit_pricer.reporting import (
    export_report_artifacts,
    format_desk_report,
    save_risk_dashboard_chart,
)


def main() -> None:
    use_live = "--live-fred" in sys.argv or bool(os.environ.get("FRED_API_KEY"))
    if use_live and "--offline" not in sys.argv:
        try:
            client = FredTreasuryClient()
            snapshot = client.fetch_par_curve()
        except Exception as exc:
            print(f"[WARN] Live FRED fetch unavailable ({exc}); falling back to local UST snapshot.\n")
            snapshot = load_par_curve_from_csv(ROOT / "data" / "ust_par_curve_sample.csv")
    else:
        snapshot = load_par_curve_from_csv(ROOT / "data" / "ust_par_curve_sample.csv")

    curve = TreasuryYieldCurve.from_snapshot(snapshot)
    positions = load_portfolio_csv(ROOT / "data" / "sample_portfolio.csv")
    report = analyze_portfolio(positions, curve, settlement_date=curve.as_of_date)

    print(format_desk_report(report, curve))

    out_dir = ROOT / "output"
    export_report_artifacts(report, curve, out_dir)
    save_risk_dashboard_chart(report, curve, out_dir / "credit_risk_hedge_dashboard.png")
    print(f"\nArtifacts & chart written to: {out_dir}")


if __name__ == "__main__":
    main()
