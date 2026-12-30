# Credit Bond Pricer & US Treasury Key-Rate Risk Engine

An institutional-grade fixed-income pricing, spread analytics, and key-rate US Treasury hedging engine built in Python (`NumPy`, `SciPy`, `Pandas`, `pytest`, FRED API).

Ingests daily US Treasury Constant Maturity (CMT) Par Yield Curves from FRED, bootstraps exact zero-coupon spot curves, prices Investment-Grade (IG) and High-Yield (HY) fixed-rate corporate bonds, aggregates portfolio interest-rate and credit-spread sensitivities across `2Y`, `5Y`, `10Y`, and `30Y` key-rate buckets, and solves for exact On-The-Run (OTR) US Treasury hedge notionals.

---

## Core Capabilities

1. **Daily US Treasury Par Curve Ingestion (FRED API)**
   - Ingests all 11 Federal Reserve H.15 / FRED Constant Maturity Treasury par yield series (`DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`, `DGS20`, `DGS30`) via the official FRED JSON API (`FRED_API_KEY`) or keyless public FRED CSV endpoint.
   - Automatically skips weekend/holiday missing observations (`"."`) with configurable lookback, and supports local CSV snapshots for deterministic offline runs and CI tests.

2. **Exact Par-to-Zero Bootstrapping & Key-Rate Curve Engine**
   - Interpolates observed par yields onto the semi-annual coupon grid (`0.5Y..30.0Y`) via monotone shape-preserving PCHIP interpolation.
   - Sequentially bootstraps discount factors $DF(t_k)$ such that every observed semi-annual par US Treasury reprices to **100.000000** to machine precision (`< 1e-10`):
     $$DF(t_k) = \frac{1 - \frac{y_{\text{par}}(t_k)}{2}\sum_{j=1}^{k-1} DF(t_j)}{1 + \frac{y_{\text{par}}(t_k)}{2}}$$
   - Implements Ho (1992) triangular key-rate tent shifts across `(2Y, 5Y, 10Y, 30Y)` forming an exact partition of unity ($\sum_k w_k(t) \equiv 1\ \forall t \ge 0$), so bucketed key-rate DV01s reconcile cleanly to parallel curve DV01.

3. **IG / HY Corporate Bond Pricing & Risk Analytics**
   - Backward-rolled coupon schedules and institutional day-count conventions (`30/360` US Bond Basis for corporates, `ACT/ACT` ICMA for Treasuries, `ACT/365`, `ACT/360`) with exact accrued interest and clean/dirty pricing.
   - **YTM**: Brent root-finding (`scipy.optimize.brentq`) on semi-annual bond-equivalent yield.
   - **G-Spread**: $\text{YTM} - y_{\text{UST, par}}(T)$ linearly interpolated on the US Treasury par curve at exact remaining maturity.
   - **Z-Spread**: Zero-volatility spread solved against the bootstrapped spot zero curve (supports both standard US Corporate semi-annual compounding and annual compounding $P = \sum_t \frac{CF_t}{(1 + r_t + z)^t}$).
   - **Duration & Convexity**: Exact analytical Macaulay Duration, Modified Duration, Effective Spread Duration, and Convexity.
   - **DV01 & CS01**: Yield DV01, Parallel UST Curve DV01 (holding Z-spread constant), CS01 (bumping Z-spread holding the UST curve constant), and Key-Rate DV01s (`KRDV01`) at `2Y`, `5Y`, `10Y`, `30Y`.

4. **Portfolio Bucket Aggregation & Exact US Treasury Hedge Solver**
   - Aggregates position valuation, IG vs HY credit-tier metrics, total DV01, total CS01, and `2Y / 5Y / 10Y / 30Y` bucket KRDV01s across long and short positions.
   - Constructs OTR par US Treasury hedging instruments (`UST 2Y`, `UST 5Y`, `UST 10Y`, `UST 30Y`) and computes the $4 \times 4$ key-rate Jacobian matrix $H$, where $H_{i,j}$ is the KRDV01 in bucket $i$ per \$1 par of Treasury $j$.
   - Solves $H \mathbf{n} = -\mathbf{p}$ for exact signed US Treasury hedge notionals $\mathbf{n}$ that eliminate cross-bucket coupon leakage and drive post-hedge residual KRDV01 to **\$0.0000** in every bucket while preserving 100% of pure credit CS01 exposure.
   - Verifies hedge effectiveness via full nonlinear repricing under parallel shocks (`+1bp`, `±25bp`) and curve twists (Bear Steepener, Bull Flattener).

---

## Quickstart

```bash
# Install in editable mode (optional — pyproject.toml configures pythonpath=["src"])
pip install -e ".[dev]"

# Run the full pytest verification suite
pytest

# Run the Desk Proof on the bundled $80MM IG/HY credit book (offline UST snapshot)
python3 scripts/run_desk_proof.py --offline

# Run with live daily US Treasury Par Yield Curve from FRED
export FRED_API_KEY="your_fred_api_key"
python3 -m credit_pricer.cli --live-fred --output-dir output --chart output/dashboard.png

# Run with literal annual-compounded Z-spread formula P = sum CF_t / (1 + r_t + z)^t
PYTHONPATH=src python3 -m credit_pricer.cli --z-compounding annual
```

---

## Sample Desk Proof Output (`$80MM` IG/HY Corporate Book)

Evaluated on the bundled 10-bond IG/HY portfolio (`data/sample_portfolio.csv`) against the `2025-03-14` US Treasury par curve (`data/ust_par_curve_sample.csv`):

| Bucket | Benchmark | UST Par Coupon | UST ModD | UST DV01 / \$1MM | Portfolio KRDV01 | Exact UST Hedge Notional | Post-Hedge Residual DV01 |
|---|---|---:|---:|---:|---:|---:|---:|
| **2Y** | UST 2Y | 4.020% | 1.903 | \$190.25 | +\$4,279.87 | **SELL \$22,496,560** | \$0.0000 |
| **5Y** | UST 5Y | 4.090% | 4.481 | \$448.45 | +\$13,222.64 | **SELL \$29,485,051** | \$0.0000 |
| **10Y** | UST 10Y | 4.310% | 8.055 | \$810.02 | +\$20,875.47 | **SELL \$25,771,603** | \$0.0000 |
| **30Y** | UST 30Y | 4.620% | 16.146 | \$1,626.50 | +\$11,616.69 | **SELL \$7,142,148** | \$0.0000 |

- **Portfolio Summary**: Notional \$80.00MM | Market Value \$82.35MM | WAvg YTM 5.80% | WAvg G-Spread 157.1 bps | WAvg Z-Spread 157.7 bps | WAvg Mod Duration 6.04 | Parallel Curve DV01 **\$49,994.68** | Total CS01 **\$49,526.64**
- **Exact Hedge Reconciliation**: Sum of Bucket KRDV01 **+\$49,994.67** vs Parallel Curve DV01 **+\$49,994.68** | Total UST Hedge **-\$84,895,362** | Post-Hedge Parallel DV01 **-\$0.0009**
- **Full Nonlinear Repricing Verification**:
  - `Parallel +1bp UST`: Unhedged `-$49,966.86` -> Net Hedged `+$0.15` (**100.00% effectiveness**)
  - `Parallel +25bp UST`: Unhedged `-$1,232,718.29` -> Net Hedged `+$103.85` (**99.99% effectiveness**)
  - `Bear Steepener (2Y 0bp / 10Y-30Y +25bp)`: Unhedged `-$1,013,834.73` -> Net Hedged `+$61.18` (**99.99% effectiveness**)
  - `Bull Flattener (2Y +10bp / 10Y-30Y -20bp)`: Unhedged `+$740,580.40` -> Net Hedged `+$24.91` (**100.00% effectiveness**)

---

## Repository Structure

```text
src/credit_pricer/
├── conventions.py   # 30/360 US, ACT/ACT ICMA, ACT/365, ACT/360, coupon schedules, accrued interest
├── fred_client.py   # FRED JSON API & public CSV client + CSV snapshot persistence
├── curve.py         # Par-to-zero bootstrapping, discount factors, parallel & Ho key-rate bumps
├── bond.py          # CorporateBond (IG/HY) & ParTreasuryInstrument cashflow models
├── analytics.py     # YTM, G-Spread, Z-Spread, Duration, Convexity, DV01, CS01, KRDV01
├── portfolio.py     # Portfolio risk aggregation, 4x4 UST hedge solver, nonlinear stress tests
├── reporting.py     # Institutional desk blotter formatter, CSV/JSON export, matplotlib dashboard
└── cli.py           # `credit-pricer` CLI entrypoint
data/
├── sample_portfolio.csv       # 10-bond ($80MM) IG & HY corporate credit portfolio (2Y-30Y)
└── ust_par_curve_sample.csv   # Reproducible US Treasury CMT par curve snapshot
scripts/
└── run_desk_proof.py          # End-to-end desk proof & artifact generator
tests/                         # Comprehensive pytest suite (50 unit & integration tests)
```
