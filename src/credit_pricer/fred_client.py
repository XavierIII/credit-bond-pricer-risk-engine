"""FRED API client for daily US Treasury Constant Maturity (CMT) Par Yield Curves.

Supports:
1. Official FRED JSON API (requires ``FRED_API_KEY`` env var or ``api_key`` arg).
2. Public FRED CSV endpoint (keyless HTTP fallback when ``allow_public_csv=True``).
3. Local CSV persistence and an embedded realistic offline UST par curve snapshot
   for deterministic testing and offline desk runs.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests

# Official Federal Reserve H.15 / FRED Constant Maturity US Treasury Par Yield Series
FRED_TREASURY_SERIES: Dict[str, float] = {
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

SERIES_TENOR_LABELS: Dict[str, str] = {
    "DGS1MO": "1M",
    "DGS3MO": "3M",
    "DGS6MO": "6M",
    "DGS1": "1Y",
    "DGS2": "2Y",
    "DGS3": "3Y",
    "DGS5": "5Y",
    "DGS7": "7Y",
    "DGS10": "10Y",
    "DGS20": "20Y",
    "DGS30": "30Y",
}


class FredClientError(RuntimeError):
    """Raised when US Treasury par curve data cannot be retrieved or parsed."""


@dataclass(frozen=True)
class ParCurveSnapshot:
    """Daily US Treasury Par Yield Curve snapshot (yields in decimal, e.g. 0.0431 = 4.31%)."""

    as_of_date: date
    par_yields: Dict[float, float]
    source: str = "FRED"
    series_dates: Optional[Dict[str, date]] = None

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy DataFrame sorted by maturity_years."""
        inv_map = {v: k for k, v in FRED_TREASURY_SERIES.items()}
        rows = []
        for tenor in sorted(self.par_yields):
            sid = inv_map.get(tenor, f"T{tenor:g}Y")
            rows.append(
                {
                    "as_of_date": self.as_of_date.isoformat(),
                    "series_id": sid,
                    "tenor": SERIES_TENOR_LABELS.get(sid, f"{tenor:g}Y"),
                    "maturity_years": tenor,
                    "par_yield_pct": self.par_yields[tenor] * 100.0,
                }
            )
        return pd.DataFrame(rows)


class FredTreasuryClient:
    """Client for ingesting daily US Treasury Par Yield Curves from FRED."""

    FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
    FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        timeout: float = 15.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("FRED_API_KEY")
        self.timeout = timeout
        self._session = session or requests.Session()

    def fetch_par_curve(
        self,
        as_of_date: Optional[date] = None,
        *,
        lookback_days: int = 10,
        allow_public_csv: bool = True,
    ) -> ParCurveSnapshot:
        """Fetch all 11 FRED CMT US Treasury par yields as of ``as_of_date``.

        Automatically skips FRED missing values (``"."`` on weekends/holidays)
        by looking back up to ``lookback_days`` calendar days.
        """
        target_date = as_of_date or date.today()
        start_date = target_date - timedelta(days=lookback_days)

        if self.api_key:
            return self._fetch_via_json_api(start_date, target_date)
        if allow_public_csv:
            return self._fetch_via_public_csv(start_date, target_date)
        raise FredClientError(
            "FRED_API_KEY is not set and allow_public_csv=False. "
            "Provide api_key, set FRED_API_KEY, or load from a local CSV snapshot."
        )

    def _fetch_via_json_api(self, start_date: date, end_date: date) -> ParCurveSnapshot:
        par_yields: Dict[float, float] = {}
        series_dates: Dict[str, date] = {}

        for series_id, tenor in FRED_TREASURY_SERIES.items():
            params = {
                "series_id": series_id,
                "api_key": self.api_key,
                "file_type": "json",
                "observation_start": start_date.isoformat(),
                "observation_end": end_date.isoformat(),
                "sort_order": "desc",
                "limit": 15,
            }
            try:
                resp = self._session.get(self.FRED_API_URL, params=params, timeout=self.timeout)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                raise FredClientError(f"FRED API request failed for {series_id}: {exc}") from exc

            obs_list = payload.get("observations", [])
            valid = None
            for obs in obs_list:
                val = str(obs.get("value", "")).strip()
                if val and val != ".":
                    valid = (date.fromisoformat(obs["date"]), float(val) / 100.0)
                    break

            if valid is None:
                raise FredClientError(
                    f"No valid FRED observation for {series_id} in [{start_date}, {end_date}]."
                )

            obs_dt, yield_dec = valid
            par_yields[tenor] = yield_dec
            series_dates[series_id] = obs_dt

        effective_date = max(series_dates.values())
        return ParCurveSnapshot(
            as_of_date=effective_date,
            par_yields=par_yields,
            source="FRED_API",
            series_dates=series_dates,
        )

    def _fetch_via_public_csv(self, start_date: date, end_date: date) -> ParCurveSnapshot:
        par_yields: Dict[float, float] = {}
        series_dates: Dict[str, date] = {}

        for series_id, tenor in FRED_TREASURY_SERIES.items():
            params = {
                "id": series_id,
                "cosd": start_date.isoformat(),
                "coed": end_date.isoformat(),
            }
            try:
                resp = self._session.get(self.FRED_CSV_URL, params=params, timeout=self.timeout)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
            except Exception as exc:
                raise FredClientError(
                    f"FRED public CSV download failed for {series_id}: {exc}"
                ) from exc

            if df.empty or df.shape[1] < 2:
                raise FredClientError(f"Empty CSV returned by FRED for {series_id}.")

            date_col, val_col = df.columns[0], df.columns[1]
            df = df.dropna(subset=[val_col])
            df = df[df[val_col].astype(str).str.strip() != "."]
            if df.empty:
                raise FredClientError(
                    f"No non-missing FRED CSV rows for {series_id} in [{start_date}, {end_date}]."
                )

            # Filter <= end_date and take latest valid observation
            df["_dt"] = pd.to_datetime(df[date_col]).dt.date
            df = df[df["_dt"] <= end_date].sort_values("_dt")
            if df.empty:
                raise FredClientError(
                    f"No FRED CSV observation on or before {end_date} for {series_id}."
                )

            last_row = df.iloc[-1]
            par_yields[tenor] = float(last_row[val_col]) / 100.0
            series_dates[series_id] = last_row["_dt"]

        effective_date = max(series_dates.values())
        return ParCurveSnapshot(
            as_of_date=effective_date,
            par_yields=par_yields,
            source="FRED_PUBLIC_CSV",
            series_dates=series_dates,
        )


def save_par_curve_to_csv(snapshot: ParCurveSnapshot, path: str | Path) -> Path:
    """Persist a ``ParCurveSnapshot`` to a tidy CSV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_dataframe().to_csv(out, index=False)
    return out


def load_par_curve_from_csv(path: str | Path) -> ParCurveSnapshot:
    """Load a ``ParCurveSnapshot`` from a CSV file.

    Accepts either ``par_yield_pct`` (percent, e.g. 4.31) or ``par_yield`` (decimal).
    """
    df = pd.read_csv(path)
    if df.empty:
        raise FredClientError(f"Curve CSV is empty: {path}")

    as_of_str = str(df["as_of_date"].iloc[0]) if "as_of_date" in df.columns else date.today().isoformat()
    as_of_dt = date.fromisoformat(as_of_str)

    par_yields: Dict[float, float] = {}
    for _, row in df.iterrows():
        if "maturity_years" in df.columns and pd.notna(row["maturity_years"]):
            tenor = float(row["maturity_years"])
            for canonical in FRED_TREASURY_SERIES.values():
                if abs(tenor - canonical) < 1e-6:
                    tenor = canonical
                    break
        elif "series_id" in df.columns and str(row["series_id"]) in FRED_TREASURY_SERIES:
            tenor = FRED_TREASURY_SERIES[str(row["series_id"])]
        else:
            raise FredClientError(f"Row missing maturity_years / recognized series_id: {row.to_dict()}")

        if "par_yield_pct" in df.columns and pd.notna(row["par_yield_pct"]):
            y = float(row["par_yield_pct"]) / 100.0
        elif "par_yield" in df.columns and pd.notna(row["par_yield"]):
            y = float(row["par_yield"])
        else:
            raise FredClientError(f"Row missing par_yield_pct / par_yield: {row.to_dict()}")
        par_yields[tenor] = y

    return ParCurveSnapshot(
        as_of_date=as_of_dt,
        par_yields=par_yields,
        source=f"CSV:{Path(path).name}",
    )


def default_offline_par_curve() -> ParCurveSnapshot:
    """Return a realistic US Treasury CMT Par Yield Curve snapshot for offline tests & demos."""
    return ParCurveSnapshot(
        as_of_date=date(2025, 3, 14),
        par_yields={
            1.0 / 12.0: 0.0434,
            0.25: 0.0431,
            0.5: 0.0427,
            1.0: 0.0408,
            2.0: 0.0402,
            3.0: 0.0403,
            5.0: 0.0409,
            7.0: 0.0420,
            10.0: 0.0431,
            20.0: 0.0462,
            30.0: 0.0462,
        },
        source="OFFLINE_UST_SNAPSHOT",
    )
