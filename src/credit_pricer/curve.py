"""US Treasury Par-to-Zero Yield Curve Bootstrapping & Key-Rate Shift Engine.

Implements:
- Monotone PCHIP interpolation of observed FRED US Treasury par yields onto the
  semi-annual coupon grid (0.5Y, 1.0Y, ..., 30.0Y).
- Exact sequential par-to-zero bootstrapping so every semi-annual par Treasury
  reprices to 100.000000 to machine precision.
- Smooth log-discount-factor interpolation for arbitrary cashflow dates.
- Parallel par-curve shifts and Ho (1992) partition-of-unity key-rate triangular
  shifts across standard hedging buckets (2Y, 5Y, 10Y, 30Y).
"""

from __future__ import annotations

from datetime import date
from typing import Dict, Literal, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from credit_pricer.fred_client import ParCurveSnapshot

CompoundingBasis = Literal["semi_annual", "annual", "continuous"]
ParInterpMethod = Literal["linear", "pchip"]
DEFAULT_KEY_RATE_TENORS: Tuple[float, ...] = (2.0, 5.0, 10.0, 30.0)


def key_rate_tent_weight(
    tenors: Union[float, np.ndarray],
    key_tenor: float,
    key_tenors: Sequence[float] = DEFAULT_KEY_RATE_TENORS,
) -> Union[float, np.ndarray]:
    """Compute Ho (1992) piecewise-linear key-rate tent weights forming a partition of unity.

    For ordered key tenors ``K_0 < K_1 < ... < K_{n-1}``:
    - ``K_0`` (e.g. 2Y): flat 1.0 for ``t <= K_0``, linearly decays to 0 at ``K_1``, 0 beyond.
    - Interior ``K_j``: rises 0->1 on ``[K_{j-1}, K_j]``, decays 1->0 on ``[K_j, K_{j+1}]``.
    - ``K_{n-1}`` (e.g. 30Y): 0 up to ``K_{n-2}``, rises 0->1 on ``[K_{n-2}, K_{n-1}]``, flat 1.0 beyond.

    At every maturity ``t >= 0``, ``sum_k weight(t, k) == 1.0`` identically.
    """
    sorted_keys = sorted(float(k) for k in key_tenors)
    if float(key_tenor) not in sorted_keys:
        raise ValueError(f"key_tenor {key_tenor} must be in key_tenors {sorted_keys}")

    idx = sorted_keys.index(float(key_tenor))
    scalar_input = np.ndim(tenors) == 0
    t = np.atleast_1d(np.asarray(tenors, dtype=float))
    w = np.zeros_like(t, dtype=float)

    if len(sorted_keys) == 1:
        w[:] = 1.0
    elif idx == 0:
        k0, k1 = sorted_keys[0], sorted_keys[1]
        w = np.where(t <= k0, 1.0, np.where(t < k1, (k1 - t) / (k1 - k0), 0.0))
    elif idx == len(sorted_keys) - 1:
        k_prev, k_last = sorted_keys[-2], sorted_keys[-1]
        w = np.where(
            t >= k_last, 1.0, np.where(t > k_prev, (t - k_prev) / (k_last - k_prev), 0.0)
        )
    else:
        k_prev, k_curr, k_next = sorted_keys[idx - 1], sorted_keys[idx], sorted_keys[idx + 1]
        rising = np.where((t > k_prev) & (t <= k_curr), (t - k_prev) / (k_curr - k_prev), 0.0)
        falling = np.where((t > k_curr) & (t < k_next), (k_next - t) / (k_next - k_curr), 0.0)
        w = rising + falling

    return float(w[0]) if scalar_input else w


class TreasuryYieldCurve:
    """Bootstrapped US Treasury zero-coupon spot curve built from par CMT yields."""

    def __init__(
        self,
        as_of_date: date,
        par_yields: Dict[float, float],
        *,
        source: str = "FRED",
        _dense_par_grid: Tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        if len(par_yields) < 2:
            raise ValueError("At least two par yield tenors are required to build a curve.")

        self.as_of_date = as_of_date
        self.source = source

        sorted_items = sorted((float(t), float(y)) for t, y in par_yields.items())
        self.observed_tenors = np.array([t for t, _ in sorted_items], dtype=float)
        self.observed_par_yields = np.array([y for _, y in sorted_items], dtype=float)

        self._par_pchip = PchipInterpolator(
            self.observed_tenors, self.observed_par_yields, extrapolate=True
        )

        # Build dense par grid: all observed short tenors (< 0.5Y) + semi-annual knots 0.5Y..max_T
        if _dense_par_grid is not None:
            self._grid_tenors, self._grid_par_yields = _dense_par_grid
        else:
            max_tenor = max(30.0, float(np.ceil(self.observed_tenors[-1] * 2.0) / 2.0))
            short_tenors = self.observed_tenors[self.observed_tenors < 0.5 - 1e-9]
            semi_tenors = np.arange(0.5, max_tenor + 1e-9, 0.5)
            self._grid_tenors = np.concatenate([short_tenors, semi_tenors])
            self._grid_par_yields = np.asarray(self._par_pchip(self._grid_tenors), dtype=float)

        # Exact sequential par-to-zero bootstrapping on semi-annual BEY basis
        self._zero_tenors, self._discount_factors = self._bootstrap_discount_factors(
            self._grid_tenors, self._grid_par_yields
        )

        # Interpolate log(DF(t)) anchored at (0, 0) -> strictly positive, C1-smooth DFs
        log_df_tenors = np.concatenate([[0.0], self._zero_tenors])
        log_dfs = np.concatenate([[0.0], np.log(self._discount_factors)])
        self._log_df_interp = PchipInterpolator(log_df_tenors, log_dfs, extrapolate=True)
        self._shift_cache: Dict[tuple, "TreasuryYieldCurve"] = {}

    @classmethod
    def from_snapshot(cls, snapshot: ParCurveSnapshot) -> "TreasuryYieldCurve":
        """Construct a ``TreasuryYieldCurve`` directly from a ``ParCurveSnapshot``."""
        return cls(
            as_of_date=snapshot.as_of_date,
            par_yields=snapshot.par_yields,
            source=snapshot.source,
        )

    @staticmethod
    def _bootstrap_discount_factors(
        grid_tenors: np.ndarray, grid_par_yields: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Bootstrap exact discount factors from semi-annual par yields.

        - For ``t <= 0.5`` (T-bills / single semi-annual payment):
          ``DF(t) = (1 + y_par(t) / 2)^(-2 * t)``
        - For semi-annual coupon-bearing par Treasuries ``t_k = 0.5 * k`` (``k >= 2``):
          ``DF(t_k) = (1 - (y_k / 2) * sum_{j=1}^{k-1} DF(t_j)) / (1 + y_k / 2)``
        """
        dfs = np.empty_like(grid_tenors, dtype=float)
        semi_df_cumsum = 0.0

        for i, (t, y) in enumerate(zip(grid_tenors, grid_par_yields)):
            if t < 0.5 - 1e-9:
                dfs[i] = (1.0 + y / 2.0) ** (-2.0 * t)
            elif abs(t - 0.5) <= 1e-9:
                df = 1.0 / (1.0 + y / 2.0)
                dfs[i] = df
                semi_df_cumsum = df
            else:
                half_y = y / 2.0
                df = (1.0 - half_y * semi_df_cumsum) / (1.0 + half_y)
                if df <= 0.0:
                    raise ValueError(
                        f"Non-positive discount factor ({df:.6f}) encountered during bootstrap at t={t}Y."
                    )
                dfs[i] = df
                semi_df_cumsum += df

        return grid_tenors, dfs

    def par_yield(
        self,
        maturity_years: Union[float, np.ndarray],
        method: ParInterpMethod = "linear",
    ) -> Union[float, np.ndarray]:
        """Return the interpolated US Treasury par yield (decimal) at ``maturity_years``.

        Uses flat extrapolation outside the observed maturity range for ``linear``
        (standard Street convention for G-spread interpolation) and PCHIP spline
        for ``pchip``.
        """
        scalar_input = np.ndim(maturity_years) == 0
        t = np.atleast_1d(np.asarray(maturity_years, dtype=float))

        if method == "linear":
            vals = np.interp(t, self.observed_tenors, self.observed_par_yields)
        elif method == "pchip":
            t_clipped = np.clip(t, self.observed_tenors[0], self.observed_tenors[-1])
            vals = np.asarray(self._par_pchip(t_clipped), dtype=float)
        else:
            raise ValueError(f"Unsupported par interpolation method: {method}")

        return float(vals[0]) if scalar_input else vals

    def discount_factor(
        self, time_years: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Evaluate the bootstrapped zero-coupon discount factor ``DF(t)``."""
        scalar_input = np.ndim(time_years) == 0
        t = np.atleast_1d(np.asarray(time_years, dtype=float))
        if np.any(t < 0.0):
            raise ValueError("time_years must be non-negative.")

        dfs = np.where(t == 0.0, 1.0, np.exp(self._log_df_interp(t)))
        return float(dfs[0]) if scalar_input else dfs

    def zero_rate(
        self,
        time_years: Union[float, np.ndarray],
        compounding: CompoundingBasis = "semi_annual",
    ) -> Union[float, np.ndarray]:
        """Return the bootstrapped spot zero rate ``r(t)`` in decimal."""
        scalar_input = np.ndim(time_years) == 0
        t = np.atleast_1d(np.asarray(time_years, dtype=float))
        if np.any(t <= 0.0):
            raise ValueError("time_years must be strictly positive for zero rates.")

        dfs = np.atleast_1d(np.asarray(self.discount_factor(t), dtype=float))
        if compounding == "semi_annual":
            rates = 2.0 * (dfs ** (-1.0 / (2.0 * t)) - 1.0)
        elif compounding == "annual":
            rates = dfs ** (-1.0 / t) - 1.0
        elif compounding == "continuous":
            rates = -np.log(dfs) / t
        else:
            raise ValueError(f"Unsupported compounding basis: {compounding}")

        return float(rates[0]) if scalar_input else rates

    def forward_rate(
        self,
        t1: float,
        t2: float,
        compounding: CompoundingBasis = "semi_annual",
    ) -> float:
        """Compute implied forward rate between ``t1`` and ``t2`` (``t2 > t1 >= 0``)."""
        if t2 <= t1 or t1 < 0.0:
            raise ValueError(f"Require 0 <= t1 < t2; got t1={t1}, t2={t2}.")
        dt = t2 - t1
        ratio = float(self.discount_factor(t1)) / float(self.discount_factor(t2))
        if compounding == "semi_annual":
            return 2.0 * (ratio ** (1.0 / (2.0 * dt)) - 1.0)
        if compounding == "annual":
            return ratio ** (1.0 / dt) - 1.0
        if compounding == "continuous":
            return float(np.log(ratio) / dt)
        raise ValueError(f"Unsupported compounding basis: {compounding}")

    def parallel_shift(self, shift_bps: float) -> "TreasuryYieldCurve":
        """Return a new curve with all par yields shifted in parallel by ``shift_bps``."""
        cache_key = ("parallel", float(shift_bps))
        if cache_key in self._shift_cache:
            return self._shift_cache[cache_key]

        shift = shift_bps * 1e-4
        shifted_obs = {
            float(t): float(y + shift)
            for t, y in zip(self.observed_tenors, self.observed_par_yields)
        }
        shifted_grid = (self._grid_tenors.copy(), self._grid_par_yields + shift)
        bumped = TreasuryYieldCurve(
            as_of_date=self.as_of_date,
            par_yields=shifted_obs,
            source=f"{self.source}[parallel {shift_bps:+.2f}bp]",
            _dense_par_grid=shifted_grid,
        )
        self._shift_cache[cache_key] = bumped
        return bumped

    def key_rate_shift(
        self,
        key_tenor: float,
        shift_bps: float,
        key_tenors: Sequence[float] = DEFAULT_KEY_RATE_TENORS,
    ) -> "TreasuryYieldCurve":
        """Return a new curve bumped at ``key_tenor`` by ``shift_bps`` using a Ho (1992) tent.

        Because the tent weights are applied directly to the par curve grid and
        sum to 1.0 identically at every maturity ``t``, the sum of all key-rate
        shifts across ``key_tenors`` equals an exact parallel par-curve shift.
        """
        cache_key = ("kr", float(key_tenor), float(shift_bps), tuple(float(k) for k in key_tenors))
        if cache_key in self._shift_cache:
            return self._shift_cache[cache_key]

        shift = shift_bps * 1e-4
        obs_weights = key_rate_tent_weight(self.observed_tenors, key_tenor, key_tenors)
        grid_weights = key_rate_tent_weight(self._grid_tenors, key_tenor, key_tenors)

        shifted_obs = {
            float(t): float(y + shift * w)
            for t, y, w in zip(self.observed_tenors, self.observed_par_yields, obs_weights)
        }
        shifted_grid = (
            self._grid_tenors.copy(),
            self._grid_par_yields + shift * grid_weights,
        )
        bumped = TreasuryYieldCurve(
            as_of_date=self.as_of_date,
            par_yields=shifted_obs,
            source=f"{self.source}[KR {key_tenor:g}Y {shift_bps:+.2f}bp]",
            _dense_par_grid=shifted_grid,
        )
        self._shift_cache[cache_key] = bumped
        return bumped

    def summary_table(self) -> pd.DataFrame:
        """Return a DataFrame comparing observed par yields, bootstrapped zero rates, and DFs."""
        rows = []
        for t, par_y in zip(self.observed_tenors, self.observed_par_yields):
            rows.append(
                {
                    "tenor_years": float(t),
                    "par_yield_pct": float(par_y) * 100.0,
                    "zero_semi_pct": float(self.zero_rate(t, "semi_annual")) * 100.0,
                    "zero_annual_pct": float(self.zero_rate(t, "annual")) * 100.0,
                    "discount_factor": float(self.discount_factor(t)),
                }
            )
        return pd.DataFrame(rows)
