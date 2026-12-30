"""Tests for FRED Treasury Par Yield Curve client and CSV persistence."""

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from credit_pricer.fred_client import (
    FRED_TREASURY_SERIES,
    FredClientError,
    FredTreasuryClient,
    default_offline_par_curve,
    load_par_curve_from_csv,
    save_par_curve_to_csv,
)


def test_fred_json_api_skips_missing_dot_observations():
    mock_session = MagicMock(spec=requests.Session)

    def fake_get(url, params=None, timeout=None):
        series_id = params["series_id"]
        tenor = FRED_TREASURY_SERIES[series_id]
        rate = 4.0 + 0.02 * tenor
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "observations": [
                {"date": "2025-03-15", "value": "."},
                {"date": "2025-03-14", "value": f"{rate:.2f}"},
            ]
        }
        return resp

    mock_session.get.side_effect = fake_get
    client = FredTreasuryClient(api_key="TEST_KEY", session=mock_session)
    snap = client.fetch_par_curve(as_of_date=date(2025, 3, 15))

    assert snap.as_of_date == date(2025, 3, 14)
    assert snap.source == "FRED_API"
    assert len(snap.par_yields) == len(FRED_TREASURY_SERIES)
    assert snap.par_yields[10.0] == pytest.approx(0.0420)


def test_fred_public_csv_fallback_parses_latest_valid_row():
    mock_session = MagicMock(spec=requests.Session)

    def fake_get(url, params=None, timeout=None):
        series_id = params["id"]
        tenor = FRED_TREASURY_SERIES[series_id]
        rate = 4.10 + 0.01 * tenor
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.text = (
            f"observation_date,{series_id}\n"
            f"2025-03-13,{rate - 0.05:.2f}\n"
            f"2025-03-14,{rate:.2f}\n"
            f"2025-03-15,.\n"
        )
        return resp

    mock_session.get.side_effect = fake_get
    client = FredTreasuryClient(api_key=None, session=mock_session)
    snap = client.fetch_par_curve(as_of_date=date(2025, 3, 15), allow_public_csv=True)

    assert snap.as_of_date == date(2025, 3, 14)
    assert snap.source == "FRED_PUBLIC_CSV"
    assert snap.par_yields[2.0] == pytest.approx(0.0412)


def test_fred_client_raises_on_no_valid_observations():
    mock_session = MagicMock(spec=requests.Session)
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"observations": [{"date": "2025-03-15", "value": "."}]}
    mock_session.get.return_value = resp

    client = FredTreasuryClient(api_key="TEST_KEY", session=mock_session)
    with pytest.raises(FredClientError):
        client.fetch_par_curve(as_of_date=date(2025, 3, 15))


def test_csv_round_trip(tmp_path: Path):
    snap = default_offline_par_curve()
    out_csv = tmp_path / "ust_curve.csv"
    save_par_curve_to_csv(snap, out_csv)

    loaded = load_par_curve_from_csv(out_csv)
    assert loaded.as_of_date == snap.as_of_date
    for k, v in snap.par_yields.items():
        assert loaded.par_yields[k] == pytest.approx(v, abs=1e-12)
