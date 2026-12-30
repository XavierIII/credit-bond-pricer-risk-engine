"""FRED API ingestion and local curve loader for daily US Treasury Par Yield Curves."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from credit_risk_engine.curves import InterpolationMethod, TreasuryCurve

# Federal Reserve H.15 Constant Maturity US Treasury Par Yield Series (FRED)
FRED_TREASURY_SERIES: dict[str, float] = {
    "DGS1MO": 1.0 / 12.0,
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS3": 3.0,
    "DGS5": 5.0,
    "DGS7": 7.0,
    "DGS10": 10.0,
    "DGS20": 20.0,
    "DGS30": 30.0,
}

FRED_API_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_PUBLIC_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


class FredClientError(RuntimeError):
    """Raised when FRED Treasury curve ingestion fails."""


class FredTreasuryClient:
    """Ingests daily US Treasury par yield curves from the FRED API (with CSV/disk caching).

    Supports:
    1. Official FRED JSON API when ``api_key`` (or ``FRED_API_KEY`` env var) is provided.
    2. Public FRED CSV endpoint (no API key required) when ``allow_public_csv_fallback=True``.
    3. Local disk cache (JSON) for reproducible, offline-capable desk runs.
    """

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
        timeout_seconds: float = 15.0,
        allow_public_csv_fallback: bool = True,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("FRED_API_KEY", "").strip()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.timeout_seconds = timeout_seconds
        self.allow_public_csv_fallback = allow_public_csv_fallback
        self.session = session or requests.Session()

    def _cache_path(self, target_date: date) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"ust_curve_{target_date.isoformat()}.json"

    def _fetch_series_via_api(
        self,
        series_id: str,
        start_date: date,
        end_date: date,
    ) -> tuple[date, float]:
        params = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "observation_start": start_date.isoformat(),
            "observation_end": end_date.isoformat(),
            "sort_order": "desc",
        }
        resp = self.session.get(
            FRED_API_OBSERVATIONS_URL,
            params=params,
            timeout=self.timeout_seconds,
        )
        if resp.status_code != 200:
            raise FredClientError(
                f"FRED API HTTP {resp.status_code} for {series_id}: {resp.text[:200]}"
            )
        payload: dict[str, Any] = resp.json()
        observations = payload.get("observations", [])
        for obs in observations:
            raw_val = str(obs.get("value", ".")).strip()
            if raw_val and raw_val != ".":
                obs_date = date.fromisoformat(obs["date"])
                return obs_date, float(raw_val) / 100.0
        raise FredClientError(
            f"No valid FRED observation for {series_id} between {start_date} and {end_date}."
        )

    def _fetch_series_via_public_csv(
        self,
        series_id: str,
        start_date: date,
        end_date: date,
    ) -> tuple[date, float]:
        params = {
            "id": series_id,
            "cosd": start_date.isoformat(),
            "coed": end_date.isoformat(),
        }
        resp = self.session.get(
            FRED_PUBLIC_CSV_URL,
            params=params,
            timeout=self.timeout_seconds,
        )
        if resp.status_code != 200:
            raise FredClientError(
                f"FRED CSV HTTP {resp.status_code} for {series_id}: {resp.text[:200]}"
            )
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        # Skip header row, iterate newest first
        for line in reversed(lines[1:]):
            parts = line.split(",")
            if len(parts) < 2:
                continue
            obs_str, val_str = parts[0].strip(), parts[1].strip()
            if val_str and val_str != ".":
                obs_date = date.fromisoformat(obs_str)
                if start_date <= obs_date <= end_date:
                    return obs_date, float(val_str) / 100.0
        raise FredClientError(
            f"No valid FRED CSV observation for {series_id} between {start_date} and {end_date}."
        )

    def fetch_par_curve(
        self,
        as_of_date: date | str | None = None,
        lookback_days: int = 10,
        interpolation: InterpolationMethod = "pchip",
        use_cache: bool = True,
    ) -> TreasuryCurve:
        """Fetch a daily US Treasury Par Yield Curve on or immediately prior to `as_of_date`."""
        target = (
            date.today()
            if as_of_date is None
            else (date.fromisoformat(as_of_date) if isinstance(as_of_date, str) else as_of_date)
        )

        cache_file = self._cache_path(target)
        if use_cache and cache_file is not None and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            par_dict = {float(k): float(v) for k, v in cached["par_yields"].items()}
            return TreasuryCurve.from_par_dict(
                as_of_date=date.fromisoformat(cached["as_of_date"]),
                par_yields_by_tenor=par_dict,
                interpolation=interpolation,
                source=f"FRED (cached {cached['as_of_date']})",
            )

        if not self.api_key and not self.allow_public_csv_fallback:
            raise FredClientError(
                "FRED_API_KEY is not set and public CSV fallback is disabled."
            )

        start_date = target - timedelta(days=lookback_days)
        par_by_tenor: dict[float, float] = {}
        observed_dates: list[date] = []

        for series_id, tenor_years in FRED_TREASURY_SERIES.items():
            if self.api_key:
                obs_date, yld = self._fetch_series_via_api(series_id, start_date, target)
                source_tag = "FRED API"
            else:
                obs_date, yld = self._fetch_series_via_public_csv(series_id, start_date, target)
                source_tag = "FRED CSV"
            par_by_tenor[tenor_years] = yld
            observed_dates.append(obs_date)

        effective_date = max(observed_dates)

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "requested_date": target.isoformat(),
                "as_of_date": effective_date.isoformat(),
                "par_yields": {str(k): v for k, v in sorted(par_by_tenor.items())},
            }
            cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

        return TreasuryCurve.from_par_dict(
            as_of_date=effective_date,
            par_yields_by_tenor=par_by_tenor,
            interpolation=interpolation,
            source=f"{source_tag} ({effective_date.isoformat()})",
        )


def load_curve_from_csv(
    csv_path: str | Path,
    as_of_date: date | str | None = None,
    interpolation: InterpolationMethod = "pchip",
) -> TreasuryCurve:
    """Load a US Treasury Par Yield Curve from a local CSV file.

    Expected columns: ``date`` plus any subset of FRED series IDs (``DGS1MO``, ``DGS3MO``, ...,
    ``DGS30``) with yields in percentage points (e.g., ``4.35`` for 4.35%). If ``as_of_date``
    is omitted, selects the latest date in the CSV; otherwise selects the latest date on or
    before ``as_of_date``.
    """
    path = Path(csv_path)
    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError(f"Curve CSV {path} must contain a 'date' column.")

    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values("date")

    if as_of_date is not None:
        target = date.fromisoformat(as_of_date) if isinstance(as_of_date, str) else as_of_date
        eligible = df[df["date"] <= target]
        if eligible.empty:
            raise ValueError(f"No curve observation on or before {target} in {path}.")
        row = eligible.iloc[-1]
    else:
        row = df.iloc[-1]

    obs_date: date = row["date"]
    par_by_tenor: dict[float, float] = {}
    for series_id, tenor_years in FRED_TREASURY_SERIES.items():
        if series_id in df.columns and pd.notna(row[series_id]):
            par_by_tenor[tenor_years] = float(row[series_id]) / 100.0

    if len(par_by_tenor) < 2:
        raise ValueError(f"Curve row for {obs_date} in {path} has fewer than 2 valid tenors.")

    return TreasuryCurve.from_par_dict(
        as_of_date=obs_date,
        par_yields_by_tenor=par_by_tenor,
        interpolation=interpolation,
        source=f"CSV:{path.name} ({obs_date.isoformat()})",
    )
