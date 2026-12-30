"""Command-line interface for the Credit Bond Pricer & Risk Engine."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from credit_risk_engine.fred_client import FredTreasuryClient, load_curve_from_csv
from credit_risk_engine.portfolio import PortfolioRiskEngine, load_portfolio_csv
from credit_risk_engine.report import export_report_artifacts, format_desk_report


def _default_data_dir() -> Path:
    """Locate the bundled `data/` directory relative to the repo root."""
    return Path(__file__).resolve().parents[2] / "data"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit-risk-engine",
        description="Price IG/HY corporate bonds, aggregate 2Y/5Y/10Y/30Y key-rate risk, and compute exact US Treasury hedge notionals.",
    )
    parser.add_argument(
        "--curve-source",
        choices=["sample", "fred", "csv"],
        default="sample",
        help="Source for daily US Treasury Par Yield Curve (default: sample).",
    )
    parser.add_argument(
        "--curve-csv",
        type=Path,
        default=_default_data_dir() / "sample_treasury_curves.csv",
        help="Path to local Treasury par yield curve CSV (used with --curve-source sample|csv).",
    )
    parser.add_argument(
        "--portfolio",
        type=Path,
        default=_default_data_dir() / "sample_ig_hy_portfolio.csv",
        help="Path to corporate bond portfolio CSV.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Valuation / settlement date in YYYY-MM-DD format (defaults to latest curve date).",
    )
    parser.add_argument(
        "--z-compounding",
        choices=["annual", "semiannual"],
        default="annual",
        help="Z-spread compounding convention (default: annual -> P = sum CF_t / (1 + r_t + z)^t).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/fred"),
        help="Local disk cache directory for FRED API observations.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write CSV tables and desk_risk_blotter.txt.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    target_date = date.fromisoformat(args.date) if args.date else None

    if args.curve_source == "fred":
        client = FredTreasuryClient(cache_dir=args.cache_dir)
        curve = client.fetch_par_curve(as_of_date=target_date)
    else:
        curve = load_curve_from_csv(args.curve_csv, as_of_date=target_date)

    positions = load_portfolio_csv(args.portfolio)
    engine = PortfolioRiskEngine(
        curve=curve,
        settlement_date=target_date or curve.as_of_date,
        z_spread_compounding=args.z_compounding,
    )
    report = engine.run(positions)

    print(format_desk_report(report))

    if args.output_dir is not None:
        paths = export_report_artifacts(report, args.output_dir)
        print(f"\nExported {len(paths)} desk artifacts to: {args.output_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
