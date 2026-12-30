"""Command-line interface for the Credit Bond Pricer & US Treasury Risk Engine."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

from credit_pricer.curve import TreasuryYieldCurve
from credit_pricer.fred_client import (
    FredTreasuryClient,
    default_offline_par_curve,
    load_par_curve_from_csv,
)
from credit_pricer.portfolio import analyze_portfolio, load_portfolio_csv
from credit_pricer.reporting import (
    export_report_artifacts,
    format_desk_report,
    save_risk_dashboard_chart,
)


def _default_repo_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit-pricer",
        description="Price IG/HY corporate bonds off FRED US Treasury curves and compute exact key-rate UST hedges.",
    )
    parser.add_argument(
        "--portfolio",
        type=Path,
        default=None,
        help="Path to corporate bond portfolio CSV (defaults to bundled sample_portfolio.csv).",
    )
    parser.add_argument(
        "--curve-csv",
        type=Path,
        default=None,
        help="Load US Treasury par curve from local CSV instead of calling FRED.",
    )
    parser.add_argument(
        "--live-fred",
        action="store_true",
        help="Fetch live US Treasury Par Yield Curve from FRED (uses FRED_API_KEY or public CSV endpoint).",
    )
    parser.add_argument(
        "--fred-api-key",
        type=str,
        default=None,
        help="Optional FRED API key (overrides FRED_API_KEY environment variable).",
    )
    parser.add_argument(
        "--as-of",
        type=str,
        default=None,
        help="Valuation / curve lookup date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--z-compounding",
        choices=("semi_annual", "annual"),
        default="semi_annual",
        help="Compounding convention for Z-spread (default: semi_annual Bloomberg YAS).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to export CSV/JSON risk reports.",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=None,
        help="Optional output PNG path for the 3-panel risk & hedge dashboard.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    data_dir = _default_repo_data_dir()
    portfolio_path = args.portfolio or (data_dir / "sample_portfolio.csv")
    as_of_dt = date.fromisoformat(args.as_of) if args.as_of else None

    if args.curve_csv is not None:
        snapshot = load_par_curve_from_csv(args.curve_csv)
    elif args.live_fred:
        client = FredTreasuryClient(api_key=args.fred_api_key)
        snapshot = client.fetch_par_curve(as_of_date=as_of_dt)
    else:
        default_csv = data_dir / "ust_par_curve_sample.csv"
        snapshot = (
            load_par_curve_from_csv(default_csv)
            if default_csv.exists()
            else default_offline_par_curve()
        )

    curve = TreasuryYieldCurve.from_snapshot(snapshot)
    positions = load_portfolio_csv(portfolio_path)
    settlement = as_of_dt or curve.as_of_date

    report = analyze_portfolio(
        positions,
        curve,
        settlement_date=settlement,
        z_compounding=args.z_compounding,
    )

    print(format_desk_report(report, curve))

    if args.output_dir is not None:
        exported = export_report_artifacts(report, curve, args.output_dir)
        print("\nExported risk artifacts:")
        for k, p in exported.items():
            print(f"  - {k}: {p}")

    if args.chart is not None:
        chart_file = save_risk_dashboard_chart(report, curve, args.chart)
        if chart_file is not None:
            print(f"\nSaved risk dashboard chart: {chart_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
