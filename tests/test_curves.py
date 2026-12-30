"""Tests for TreasuryCurve bootstrapping, key-rate tent weights, and FRED client ingestion."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from credit_risk_engine.curves import DEFAULT_KEY_TENORS, TreasuryCurve, key_rate_tent_weights
from credit_risk_engine.fred_client import (
    FRED_TREASURY_SERIES,
    FredClientError,
    FredTreasuryClient,
    load_curve_from_csv,
)


@pytest.fixture
def sample_curve() -> TreasuryCurve:
    return TreasuryCurve.from_par_dict(
        as_of_date=date(2026, 12, 30),
        par_yields_by_tenor={
            1.0 / 12.0: 0.0430,
            0.25: 0.0426,
            0.5: 0.0422,
            1.0: 0.0418,
            2.0: 0.0415,
            3.0: 0.0418,
            5.0: 0.0426,
            7.0: 0.0436,
            10.0: 0.0447,
            20.0: 0.0471,
            30.0: 0.0475,
        },
        source="fixture",
    )


def test_bootstrapped_zero_curve_reprices_all_par_treasuries_to_100(sample_curve: TreasuryCurve) -> None:
    """Every semi-annual par bond from 0.5Y to 30Y must reprice to exactly 100.000000."""
    for tenor in [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]:
        c = float(sample_curve.par_yield(tenor))
        n_periods = int(round(tenor * 2))
        times = np.arange(1, n_periods + 1, dtype=np.float64) * 0.5
        cfs = np.full(n_periods, 100.0 * c / 2.0)
        cfs[-1] += 100.0

        # Reprice via discount factors
        dfs = np.asarray(sample_curve.discount_factor(times))
        price_df = float(np.dot(cfs, dfs))
        assert price_df == pytest.approx(100.0, abs=1e-10)

        # Reprice via annual spot rates: P = sum CF_t / (1 + r_t)^t
        r_ann = np.asarray(sample_curve.spot_rate(times, compounding="annual"))
        price_ann = float(np.sum(cfs / ((1.0 + r_ann) ** times)))
        assert price_ann == pytest.approx(100.0, abs=1e-10)

        # Reprice via semi-annual spot rates: P = sum CF_t / (1 + s_t/2)^(2t)
        s_semi = np.asarray(sample_curve.spot_rate(times, compounding="semiannual"))
        price_semi = float(np.sum(cfs / ((1.0 + s_semi / 2.0) ** (2.0 * times))))
        assert price_semi == pytest.approx(100.0, abs=1e-10)


def test_key_rate_tent_weights_partition_of_unity() -> None:
    test_grid = np.linspace(0.05, 40.0, 400)
    weights = key_rate_tent_weights(test_grid, DEFAULT_KEY_TENORS)
    assert weights.shape == (400, 4)
    assert np.all(weights >= 0.0)
    assert np.all(weights <= 1.0)
    # Partition of unity at EVERY maturity
    np.testing.assert_allclose(weights.sum(axis=1), np.ones(400), atol=1e-12)

    # Exact Kronecker delta at each key tenor
    key_w = key_rate_tent_weights(DEFAULT_KEY_TENORS, DEFAULT_KEY_TENORS)
    np.testing.assert_allclose(key_w, np.eye(4), atol=1e-12)


def test_sum_of_key_rate_shifts_equals_parallel_shift(sample_curve: TreasuryCurve) -> None:
    bump = 5.0  # 5 bps
    par_shifted = sample_curve.parallel_shift(bump)
    sum_delta = np.zeros_like(sample_curve.par_yields)
    for k in DEFAULT_KEY_TENORS:
        kr_curve = sample_curve.key_rate_shift(k, bump)
        sum_delta += kr_curve.par_yields - sample_curve.par_yields
    np.testing.assert_allclose(
        sample_curve.par_yields + sum_delta,
        par_shifted.par_yields,
        atol=1e-14,
    )


def test_load_curve_from_bundled_csv() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    csv_path = repo_root / "data" / "sample_treasury_curves.csv"
    curve = load_curve_from_csv(csv_path, as_of_date="2026-12-29")
    assert curve.as_of_date == date(2026, 12, 29)
    assert curve.par_yield(10.0) == pytest.approx(0.0446, abs=1e-12)
    assert curve.par_yield(30.0) == pytest.approx(0.0474, abs=1e-12)


def test_fred_client_parses_json_skips_missing_and_caches(tmp_path: Path) -> None:
    class MockResponse:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    class MockSession:
        def __init__(self) -> None:
            self.calls = 0

        def get(self, url: str, params: dict[str, str], timeout: float) -> MockResponse:
            self.calls += 1
            sid = params["series_id"]
            base_rate = 4.0 + 0.03 * FRED_TREASURY_SERIES[sid]
            # Simulate a holiday "." on 2026-12-25 and valid print on 2026-12-24
            return MockResponse(
                200,
                {
                    "observations": [
                        {"date": "2026-12-25", "value": "."},
                        {"date": "2026-12-24", "value": f"{base_rate:.4f}"},
                    ]
                },
            )

    session = MockSession()
    client = FredTreasuryClient(api_key="test-key", cache_dir=tmp_path, session=session)  # type: ignore[arg-type]

    curve1 = client.fetch_par_curve(as_of_date=date(2026, 12, 25))
    assert curve1.as_of_date == date(2026, 12, 24)
    assert session.calls == len(FRED_TREASURY_SERIES)
    assert curve1.par_yield(10.0) == pytest.approx(0.0430, abs=1e-6)

    # Second call should hit disk cache with zero additional HTTP requests
    curve2 = client.fetch_par_curve(as_of_date=date(2026, 12, 25))
    assert session.calls == len(FRED_TREASURY_SERIES)
    assert curve2.par_yield(10.0) == pytest.approx(curve1.par_yield(10.0), abs=1e-12)


def test_fred_client_raises_without_key_when_fallback_disabled() -> None:
    client = FredTreasuryClient(api_key="", allow_public_csv_fallback=False)
    with pytest.raises(FredClientError):
        client.fetch_par_curve(as_of_date=date(2026, 12, 30), use_cache=False)
