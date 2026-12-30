"""Standalone desk demonstration: price a $100M IG/HY credit book and compute exact UST hedges."""

from __future__ import annotations

from pathlib import Path

from credit_risk_engine import (
    PortfolioRiskEngine,
    export_report_artifacts,
    format_desk_report,
    load_curve_from_csv,
    load_portfolio_csv,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    curve = load_curve_from_csv(repo_root / "data" / "sample_treasury_curves.csv")
    positions = load_portfolio_csv(repo_root / "data" / "sample_ig_hy_portfolio.csv")

    engine = PortfolioRiskEngine(curve=curve, settlement_date=curve.as_of_date)
    report = engine.run(positions)

    print(format_desk_report(report))

    out_dir = repo_root / "output" / "desk_demo"
    artifacts = export_report_artifacts(report, out_dir)
    print(f"\nSaved {len(artifacts)} files to {out_dir}")


if __name__ == "__main__":
    main()
