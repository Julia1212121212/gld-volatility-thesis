# Volatility-Managed Gold Exposure

Replication code for the MSc Quantitative Finance thesis:

**Does Forecasting Complexity Pay in Volatility-Managed Gold Exposure?**

This project studies whether more complex volatility forecasts improve a long-only, volatility-managed position in SPDR Gold Shares (GLD). The empirical pipeline follows the forecast through four stages:

1. construction of a close-to-close daily risk proxy;
2. rolling one-day-ahead volatility forecasting;
3. real-time log-to-variance calibration;
4. self-financing portfolio implementation with constraints and trading costs.

## Main empirical design

The recommended baseline uses:

- **Tradable asset:** SPDR Gold Shares (`GLD`)
- **Daily risk proxy:** squared close-to-open return plus Rogers--Satchell intraday variance
- **Forecast horizon:** one trading day
- **Standardisation window:** 252 trading days
- **Estimation window:** 756 trading days
- **Core models discussed in the thesis:** historical mean, EWMA, HAR, HAR+Macro, and Dynamic Model Averaging
- **Macro-financial predictors:** VIX, DXY returns, and changes in the 10-year TIPS real yield
- **Portfolio target:** 10% annualised volatility
- **Constraints:** long only, no leverage
- **Implementation:** return-induced weight drift, actual turnover, transaction costs, and cash allocation
- **Inference:** forecast-comparison tests and paired circular-block bootstrap analysis

The script also contains optional diagnostic and robustness routines. Not every optional output needs to be reported in the thesis.

## Repository structure

```text
gld-volatility-thesis-github/
├── README.md
├── README_CN.md
├── OUTPUTS.md
├── requirements.txt
├── environment.yml
├── CITATION.cff
├── CHANGELOG.md
├── THESIS_GITHUB_SNIPPET.tex
├── .gitignore
├── Makefile
├── src/
│   └── gold_volatility_thesis_pipeline.py
├── scripts/
│   ├── run_baseline.sh
│   ├── run_all_robustness.sh
│   └── run_self_test.sh
├── data/
│   └── README.md
├── outputs/
│   └── README.md
└── .github/
    └── workflows/
        └── self-test.yml
```

## Installation

Python 3.10 or later is recommended.

### Using `venv`

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Using Conda

```bash
conda env create -f environment.yml
conda activate gld-volatility-thesis
```

## Reproduce the baseline analysis

From the repository root:

```bash
python src/gold_volatility_thesis_pipeline.py
```

The default run writes results to:

```text
gold_thesis_corrected_outputs/yahoo_gld_overnight_rs/
```

The main output folders are:

```text
data_analysis_outputs/
model_outputs/
paper_figures/
```

## Run the internal tests

```bash
python src/gold_volatility_thesis_pipeline.py --self-test
```

The self-tests check portfolio drift, turnover, buy-and-hold trading, no-trade-band behaviour, past-only smearing timing, and DMA probability normalisation.

## Additional runs

### Alternative risk proxy

```bash
python src/gold_volatility_thesis_pipeline.py --vol-proxy close_to_close
python src/gold_volatility_thesis_pipeline.py --vol-proxy overnight_parkinson
python src/gold_volatility_thesis_pipeline.py --vol-proxy parkinson
```

### Full robustness suite

```bash
python src/gold_volatility_thesis_pipeline.py --run-all-robustness
```

This activates optional proxy, rolling-window, DMA-parameter, and smearing-window checks. These runs can be computationally expensive.

### Optional geopolitical-risk extension

```bash
python src/gold_volatility_thesis_pipeline.py \
  --run-gpr \
  --gpr-file /path/to/gpr_monthly.xlsx
```

or

```bash
python src/gold_volatility_thesis_pipeline.py \
  --run-gpr \
  --gpr-url "https://example.com/gpr_monthly.xlsx"
```

## Important output files

| File | Purpose |
|---|---|
| `sample_and_design_audit.csv` | Confirms sample dates and timing rules |
| `risk_proxy_alignment.csv` | Compares alternative variance proxies |
| `forecast_metrics_with_benchmarks.csv` | Forecast losses and bias |
| `forecast_comparison_tests.csv` | Clark--West and DM-style tests |
| `daily_dma_forecasts_and_probabilities.csv` | DMA forecasts and probabilities |
| `smearing_forecast_calibration.csv` | Direct versus calibrated variance forecasts |
| `portfolio_performance_corrected.csv` | Strategy performance |
| `strategy_daily_self_financing.csv` | Daily weights, turnover, costs, and returns |
| `weight_saturation_diagnostics_long.csv` | Weight-cap diagnostics |
| `implementation_shortfall_corrected.csv` | Opportunity-cost and trading-cost decomposition |
| `portfolio_adjustment_robustness_corrected.csv` | No-trade and turnover-cap results |
| `target_volatility_sensitivity_corrected.csv` | Alternative risk targets |
| `market_impact_sensitivity_corrected.csv` | Nonlinear trading-cost sensitivity |
| `transaction_cost_breakeven_summary_corrected.csv` | Breakeven transaction costs |
| `subsample_coverage_audit.csv` | Actual coverage of market episodes |
| `portfolio_pairwise_block_bootstrap.csv` | Portfolio-performance inference |

See [`OUTPUTS.md`](OUTPUTS.md) for a fuller description.

## Data

The script downloads public data at runtime:

- GLD and DXY from Yahoo Finance;
- VIX, the 10-year TIPS real yield, and the 3-month Treasury yield from FRED.

Raw downloaded data are not committed to this repository. See [`data/README.md`](data/README.md).

## Reproducibility notes

- The configured end date is exclusive. The default `2026-01-01` therefore keeps observations through 31 December 2025.
- A row dated `t` represents the close-to-close holding period from `C_{t-1}` to `C_t`.
- DMA forecast-origin probabilities are stored separately from probabilities updated after the outcome is observed.
- Smearing factors use only previously observed out-of-sample forecast errors.
- Turnover is measured from the return-drifted pre-trade position to the executed position.
- Crisis labels are accompanied by an explicit coverage audit.
- Results may change slightly if upstream data providers revise historical observations.

## Citation

Please cite the accompanying thesis and the archived repository release. Citation metadata are provided in [`CITATION.cff`](CITATION.cff).

Suggested thesis citation:

> Yang, Shuman. *Does Forecasting Complexity Pay in Volatility-Managed Gold Exposure?* MSc thesis, University of Amsterdam, 2026.

## Author

**Shuman Yang**  
MSc Finance, Quantitative Finance track  
University of Amsterdam

## Disclaimer

This repository is provided for academic replication. It does not constitute investment advice.
