"""US Treasury par yield curve interpolation, zero-curve bootstrapping, and key-rate shifts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from scipy.interpolate import PchipInterpolator

DEFAULT_KEY_TENORS: tuple[float, ...] = (2.0, 5.0, 10.0, 30.0)

CompoundingConvention = Literal["annual", "semiannual", "continuous"]
InterpolationMethod = Literal["pchip", "linear"]


def key_rate_tent_weights(
    tenors: np.ndarray | Sequence[float] | float,
    key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
) -> np.ndarray:
    """Compute piecewise-linear triangular (tent) key-rate weights with partition of unity.

    For sorted key tenors ``k_0 < k_1 < ... < k_{M-1}`` (default ``2Y, 5Y, 10Y, 30Y``):
    - ``t <= k_0`` receives weight ``1.0`` on ``k_0`` (flat left extrapolation).
    - ``t >= k_{M-1}`` receives weight ``1.0`` on ``k_{M-1}`` (flat right extrapolation).
    - ``k_j < t < k_{j+1}`` splits linearly between ``k_j`` and ``k_{j+1}``.

    Consequently, ``weights.sum(axis=-1) == 1.0`` identically at every maturity ``t``.

    Returns
    -------
    np.ndarray
        Shape ``(len(key_tenors),)`` for scalar input, or ``(len(tenors), len(key_tenors))``
        for 1D array input.
    """
    keys = np.asarray(sorted(key_tenors), dtype=np.float64)
    if keys.ndim != 1 or keys.size == 0:
        raise ValueError("key_tenors must be a non-empty 1D sequence of positive tenors.")

    is_scalar = np.ndim(tenors) == 0
    t_arr = np.atleast_1d(np.asarray(tenors, dtype=np.float64))
    weights = np.zeros((t_arr.size, keys.size), dtype=np.float64)

    if keys.size == 1:
        weights[:, 0] = 1.0
        return weights[0] if is_scalar else weights

    for j, kj in enumerate(keys):
        if j == 0:
            right = keys[j + 1]
            w = np.where(
                t_arr <= kj,
                1.0,
                np.where(t_arr < right, (right - t_arr) / (right - kj), 0.0),
            )
        elif j == keys.size - 1:
            left = keys[j - 1]
            w = np.where(
                t_arr >= kj,
                1.0,
                np.where(t_arr > left, (t_arr - left) / (kj - left), 0.0),
            )
        else:
            left = keys[j - 1]
            right = keys[j + 1]
            w = np.where(
                (t_arr > left) & (t_arr <= kj),
                (t_arr - left) / (kj - left),
                np.where((t_arr > kj) & (t_arr < right), (right - t_arr) / (right - kj), 0.0),
            )
        weights[:, j] = w

    return weights[0] if is_scalar else weights


@dataclass
class TreasuryCurve:
    """US Treasury par yield curve and bootstrapped zero-coupon spot curve.

    Parameters
    ----------
    as_of_date:
        Curve observation / valuation date.
    par_tenors:
        Sorted 1D array of maturities in years (e.g., ``1/12`` to ``30.0``).
    par_yields:
        Corresponding semi-annual bond-equivalent US Treasury par yields as decimals
        (e.g., ``0.0435`` for 4.35%).
    interpolation:
        Par yield interpolation method: ``"pchip"`` (default, monotone cubic) or ``"linear"``.
    source:
        Optional metadata string describing the curve source (e.g., ``"FRED"`` or ``"sample"``).
    """

    as_of_date: date
    par_tenors: np.ndarray
    par_yields: np.ndarray
    interpolation: InterpolationMethod = "pchip"
    source: str = "FRED"

    def __post_init__(self) -> None:
        tenors = np.asarray(self.par_tenors, dtype=np.float64)
        yields = np.asarray(self.par_yields, dtype=np.float64)
        if tenors.ndim != 1 or yields.ndim != 1 or tenors.size != yields.size:
            raise ValueError("par_tenors and par_yields must be 1D arrays of equal length.")
        if tenors.size < 2:
            raise ValueError("At least two par yield points are required to build a curve.")
        if np.any(tenors <= 0.0):
            raise ValueError("All par_tenors must be strictly positive.")
        if np.any(np.isnan(yields)) or np.any(np.isnan(tenors)):
            raise ValueError("par_tenors and par_yields must not contain NaN values.")

        order = np.argsort(tenors)
        self.par_tenors = tenors[order]
        self.par_yields = yields[order]

        if self.interpolation == "pchip":
            self._par_interp = PchipInterpolator(self.par_tenors, self.par_yields, extrapolate=False)
        elif self.interpolation == "linear":
            self._par_interp = None
        else:
            raise ValueError(f"Unsupported interpolation method: {self.interpolation!r}")

        self._zero_tenors, self._zero_dfs, self._zero_cont_rates = self._bootstrap_zero_curve()
        self._zero_interp = PchipInterpolator(
            self._zero_tenors, self._zero_cont_rates, extrapolate=False
        )

    @classmethod
    def from_par_dict(
        cls,
        as_of_date: date,
        par_yields_by_tenor: Mapping[float, float],
        interpolation: InterpolationMethod = "pchip",
        source: str = "FRED",
    ) -> TreasuryCurve:
        """Construct a `TreasuryCurve` from a `{tenor_years: decimal_yield}` mapping."""
        tenors = np.array(sorted(par_yields_by_tenor.keys()), dtype=np.float64)
        yields = np.array([par_yields_by_tenor[t] for t in tenors], dtype=np.float64)
        return cls(
            as_of_date=as_of_date,
            par_tenors=tenors,
            par_yields=yields,
            interpolation=interpolation,
            source=source,
        )

    def par_yield(self, t: float | np.ndarray) -> float | np.ndarray:
        """Interpolate the US Treasury par yield at maturity `t` (years), flat-extrapolated."""
        is_scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        t_clipped = np.clip(t_arr, self.par_tenors[0], self.par_tenors[-1])

        if self._par_interp is not None:
            res = np.asarray(self._par_interp(t_clipped), dtype=np.float64)
        else:
            res = np.interp(t_clipped, self.par_tenors, self.par_yields)

        return float(res[0]) if is_scalar else res

    def _bootstrap_zero_curve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bootstrap exact discount factors and continuous zero rates from semi-annual par yields.

        - Maturities ``t < 0.5Y`` are treated as zero-coupon short-end bills using BEY compounding.
        - Maturities ``t = 0.5, 1.0, 1.5, ..., max_tenor`` are bootstrapped sequentially so that
          every semi-annual par Treasury bond reprices to exactly ``100.000000``.
        """
        max_tenor = float(np.ceil(self.par_tenors[-1] * 2.0) / 2.0)
        n_semi = int(round(max_tenor * 2.0))
        semi_tenors = np.arange(1, n_semi + 1, dtype=np.float64) * 0.5
        semi_par = np.asarray(self.par_yield(semi_tenors), dtype=np.float64)

        semi_dfs = np.empty(n_semi, dtype=np.float64)
        # First semi-annual node (0.5Y): 1 = (1 + c/2) * DF(0.5)
        semi_dfs[0] = 1.0 / (1.0 + 0.5 * semi_par[0])
        cum_df = semi_dfs[0]

        for idx in range(1, n_semi):
            c_half = 0.5 * semi_par[idx]
            df = (1.0 - c_half * cum_df) / (1.0 + c_half)
            if df <= 0.0:
                raise ValueError(
                    f"Non-positive bootstrapped discount factor ({df:.6f}) at t={semi_tenors[idx]}Y."
                )
            semi_dfs[idx] = df
            cum_df += df

        # Prepend short-end maturities (< 0.5Y) if present in input par curve
        short_mask = self.par_tenors < 0.5 - 1e-9
        short_tenors = self.par_tenors[short_mask]
        if short_tenors.size > 0:
            short_par = self.par_yields[short_mask]
            short_dfs = (1.0 + 0.5 * short_par) ** (-2.0 * short_tenors)
            all_tenors = np.concatenate([short_tenors, semi_tenors])
            all_dfs = np.concatenate([short_dfs, semi_dfs])
        else:
            all_tenors = semi_tenors
            all_dfs = semi_dfs

        cont_rates = -np.log(all_dfs) / all_tenors
        return all_tenors, all_dfs, cont_rates

    def continuous_zero_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        """Return continuously compounded zero rate ``z_c(t)`` at maturity ``t`` (years)."""
        is_scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        t_clipped = np.clip(t_arr, self._zero_tenors[0], self._zero_tenors[-1])
        rates = np.asarray(self._zero_interp(t_clipped), dtype=np.float64)
        return float(rates[0]) if is_scalar else rates

    def discount_factor(self, t: float | np.ndarray) -> float | np.ndarray:
        """Return zero-coupon discount factor ``DF(t) = exp(-z_c(t) * t)``."""
        is_scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        zc = np.asarray(self.continuous_zero_rate(t_arr), dtype=np.float64)
        dfs = np.where(t_arr <= 0.0, 1.0, np.exp(-zc * t_arr))
        return float(dfs[0]) if is_scalar else dfs

    def spot_rate(
        self,
        t: float | np.ndarray,
        compounding: CompoundingConvention = "annual",
    ) -> float | np.ndarray:
        """Return bootstrapped Treasury spot rate ``r_t`` under the requested compounding convention.

        - ``"annual"``: ``DF(t) = (1 + r_t)^(-t)`` -> ``r_t = exp(z_c(t)) - 1``
        - ``"semiannual"``: ``DF(t) = (1 + r_t / 2)^(-2t)`` -> ``r_t = 2 * (exp(z_c(t) / 2) - 1)``
        - ``"continuous"``: ``DF(t) = exp(-r_t * t)`` -> ``r_t = z_c(t)``
        """
        zc = self.continuous_zero_rate(t)
        if compounding == "annual":
            res = np.expm1(zc)
        elif compounding == "semiannual":
            res = 2.0 * np.expm1(0.5 * np.asarray(zc))
        elif compounding == "continuous":
            res = zc
        else:
            raise ValueError(f"Unsupported compounding convention: {compounding!r}")

        if np.ndim(t) == 0:
            return float(res)
        return np.asarray(res, dtype=np.float64)

    def parallel_shift(self, shift_bps: float) -> TreasuryCurve:
        """Return a new `TreasuryCurve` with all par yields shifted by `shift_bps`."""
        shifted_par = self.par_yields + (shift_bps / 10_000.0)
        return TreasuryCurve(
            as_of_date=self.as_of_date,
            par_tenors=self.par_tenors.copy(),
            par_yields=shifted_par,
            interpolation=self.interpolation,
            source=f"{self.source} [parallel {shift_bps:+.2f}bp]",
        )

    def key_rate_shift(
        self,
        target_tenor: float,
        shift_bps: float,
        key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
    ) -> TreasuryCurve:
        """Return a new `TreasuryCurve` shifted by a tent function centered at `target_tenor`."""
        sorted_keys = sorted(float(k) for k in key_tenors)
        matches = [i for i, k in enumerate(sorted_keys) if abs(k - target_tenor) < 1e-6]
        if not matches:
            raise ValueError(f"target_tenor={target_tenor} not in key_tenors={sorted_keys}")
        idx = matches[0]

        weights = key_rate_tent_weights(self.par_tenors, sorted_keys)[:, idx]
        shifted_par = self.par_yields + (shift_bps / 10_000.0) * weights
        return TreasuryCurve(
            as_of_date=self.as_of_date,
            par_tenors=self.par_tenors.copy(),
            par_yields=shifted_par,
            interpolation=self.interpolation,
            source=f"{self.source} [KR {target_tenor:g}Y {shift_bps:+.2f}bp]",
        )

    def summary_table(self) -> list[dict[str, float]]:
        """Return a list of dicts summarizing par yields, annual spot, semi-annual spot, and DF."""
        rows: list[dict[str, float]] = []
        for t, y in zip(self.par_tenors, self.par_yields, strict=True):
            rows.append(
                {
                    "tenor_years": float(t),
                    "par_yield_pct": float(y * 100.0),
                    "spot_annual_pct": float(self.spot_rate(float(t), "annual") * 100.0),
                    "spot_semiannual_pct": float(self.spot_rate(float(t), "semiannual") * 100.0),
                    "discount_factor": float(self.discount_factor(float(t))),
                }
            )
        return rows
