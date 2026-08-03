
"""
Corrected MSc Quantitative Finance thesis pipeline
==================================================

Research question
-----------------
Does forecasting complexity improve volatility-managed gold exposure after
forecast calibration, portfolio constraints, self-financing rebalancing,
transaction costs, and regime variation are taken seriously?

This script preserves the thesis's substantive design:
- GLD as the main tradable gold exposure;
- historical mean, random walk, EWMA, HAR, HAR+Macro, and rolling DMA;
- VIX, DXY returns, and changes in the 10-year TIPS real yield;
- log-variance MSPE/MAE, QLIKE, Clark-West, and DM-style comparisons;
- past-only smearing calibration;
- buy-and-hold, fixed allocation, simple volatility targeting, and
  model-based volatility targeting;
- transaction costs, stress costs, implementation shortfall, no-trade bands,
  turnover caps, market impact, target-volatility sensitivity, crisis periods,
  GPR robustness, and portfolio-performance inference.

Critical corrections relative to the previous pipeline
------------------------------------------------------
1. The baseline volatility proxy is aligned with close-to-close portfolio risk.
   The recommended proxy is an overnight-adjusted Rogers-Satchell measure:
       RV_t = [log(O_t / C_{t-1})]^2 + RS_t,
   where RS_t uses O/H/L/C data for day t. Parkinson-only variance remains a
   measurement robustness check, not the recommended allocation baseline.

2. HAR predictors use only variance observations available before the holding
   period. The row dated t represents the close-to-close holding period from
   C_{t-1} to C_t; all predictors are lagged accordingly.

3. Portfolio simulation is self-financing. Turnover is measured relative to the
   pre-trade weight after return-induced drift, not relative to yesterday's
   target weight. Fixed-weight strategies therefore incur genuine rebalancing.

4. No-trade bands and turnover caps operate on the gap between the current
   drifted weight and the new target weight.

5. Implementation shortfall is decomposed into opportunity cost and trading-cost
   drag using internally consistent paper and implemented portfolios.

6. DMA predictive probabilities and updated posterior probabilities are stored
   separately. Forecast-origin inclusion plots use predictive probabilities.

7. Subsample code reports actual OOS coverage and never silently labels a partial
   late-GFC sample as the full global financial crisis.

8. GPR robustness is reproducible from a local file, a user-supplied URL, or an
   automatically discovered official monthly-data link.

9. Paired circular-block bootstrap inference is supplied for economically close
   Sharpe-ratio and certainty-equivalent differences.

Important timing convention
---------------------------
The recommended main design is a standard end-of-day academic allocation:
information available through date t-1 is used to set the weight for the
close-to-close return from t-1 to t. Because exact market-on-close execution is
idealised, the script also produces a one-period delayed-signal robustness check.
The delayed check is deliberately conservative and is labelled as such.

Required packages
-----------------
pip install numpy pandas matplotlib yfinance pandas_datareader scipy statsmodels requests beautifulsoup4 openpyxl

Example runs
------------
python gold_volatility_thesis_pipeline_corrected.py
python gold_volatility_thesis_pipeline_corrected.py --vol-proxy close_to_close
python gold_volatility_thesis_pipeline_corrected.py --run-gpr --gpr-file /path/to/gpr_monthly.xlsx
python gold_volatility_thesis_pipeline_corrected.py --run-all-robustness
python gold_volatility_thesis_pipeline_corrected.py --self-test
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import math
import os
import re
import sys
import warnings
from dataclasses import asdict, dataclass, replace
from functools import reduce
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urljoin

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import yfinance as yf
except Exception:  # pragma: no cover - dependency check
    yf = None

try:
    import pandas_datareader.data as pdr
except Exception:  # pragma: no cover - dependency check
    pdr = None

try:
    from scipy import stats as scipy_stats
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    from statsmodels.tsa.stattools import acf, adfuller
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

try:
    import requests
    from bs4 import BeautifulSoup
    REQUESTS_AVAILABLE = True
except Exception:
    REQUESTS_AVAILABLE = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter


# =============================================================================
# 1. Configuration
# =============================================================================

EPS = 1e-12
TRADING_DAYS = 252


@dataclass(frozen=True)
class Config:
    start_date: str = "2004-11-18"
    end_date: str = "2026-01-01"  # exclusive; preserves the current thesis sample

    gold_source: str = "yahoo_gld"
    vol_proxy: str = "overnight_rs"
    output_root: str = "gold_thesis_corrected_outputs"

    rolling_z_window: int = 252
    rolling_estimation_window: int = 756
    dma_filter_init_window: int = 252
    rolling_stress_window: int = 756
    min_stress_window: int = 252

    dma_alpha: float = 0.99
    dma_lambda: float = 0.99
    dma_kappa: float = 0.97
    ridge: float = 1e-6

    target_vol: float = 0.10
    target_vol_variations: Tuple[float, ...] = (0.05, 0.10, 0.15)
    min_weight: float = 0.0
    max_weight: float = 1.0
    annual_vol_floor: float = 0.01

    base_trading_cost: float = 0.0001
    stress_trading_cost_addon: float = 0.0005
    stress_quantile: float = 0.90
    no_trade_bands: Tuple[float, ...] = (0.01, 0.02, 0.05)
    turnover_caps: Tuple[float, ...] = (0.05, 0.10, 0.20)
    market_impact_coefficients: Tuple[float, ...] = (0.0005, 0.0010, 0.0020)
    breakeven_cost_bps_max: float = 50.0
    breakeven_cost_bps_step: float = 0.5

    smearing_window: int = 756
    smearing_min_periods: int = 252
    smearing_models: Tuple[str, ...] = ("HAR", "HAR_Macro", "DMA")

    gpr_page_url: str = "https://www.matteoiacoviello.com/gpr.htm"
    gpr_file: Optional[str] = None
    gpr_url: Optional[str] = None
    run_gpr: bool = False

    run_proxy_robustness: bool = False
    run_window_sensitivity: bool = False
    run_dma_parameter_sensitivity: bool = False
    run_smearing_window_sensitivity: bool = False
    run_delayed_execution_robustness: bool = True
    run_portfolio_bootstrap: bool = True

    bootstrap_replications: int = 2000
    bootstrap_block_length: int = 22
    random_seed: int = 20260727

    save_figures: bool = True
    verbose: bool = True

    @property
    def gold_spec(self) -> Mapping[str, object]:
        specs = {
            "yahoo_gld": {
                "ticker": "GLD",
                "label": "SPDR Gold Shares (GLD)",
                "auto_adjust": True,
            },
            "yahoo_gcf": {
                "ticker": "GC=F",
                "label": "COMEX gold futures continuous series (GC=F)",
                "auto_adjust": False,
            },
            "yahoo_xauusd": {
                "ticker": "XAUUSD=X",
                "label": "XAU/USD spot-like gold series",
                "auto_adjust": False,
            },
        }
        if self.gold_source not in specs:
            raise ValueError(f"Unknown gold_source={self.gold_source}; choose {list(specs)}")
        return specs[self.gold_source]

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / f"{self.gold_source}_{self.vol_proxy}"

    @property
    def analysis_dir(self) -> Path:
        return self.output_dir / "data_analysis_outputs"

    @property
    def model_dir(self) -> Path:
        return self.output_dir / "model_outputs"

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "paper_figures"


SUPPORTED_VOL_PROXIES = (
    "overnight_rs",
    "overnight_parkinson",
    "close_to_close",
    "parkinson",
)


# =============================================================================
# 2. Generic helpers
# =============================================================================


def log_message(cfg: Config, message: str) -> None:
    if cfg.verbose:
        print(message, flush=True)


def ensure_output_dirs(cfg: Config) -> None:
    for path in (cfg.output_dir, cfg.analysis_dir, cfg.model_dir, cfg.figure_dir):
        path.mkdir(parents=True, exist_ok=True)
    with open(cfg.output_dir / "run_configuration.json", "w", encoding="utf-8") as fh:
        json.dump(asdict(cfg), fh, indent=2, default=str)


def save_csv(df: pd.DataFrame, path: Path, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def add_constant(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return np.column_stack([np.ones(len(x)), x])


def fit_ridge_ols(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    a = x.T @ x + penalty
    b = x.T @ y
    try:
        return np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(a) @ b


def qlike_loss(actual_rv: Iterable[float], forecast_rv: Iterable[float]) -> np.ndarray:
    actual = np.clip(np.asarray(actual_rv, dtype=float), EPS, None)
    forecast = np.clip(np.asarray(forecast_rv, dtype=float), EPS, None)
    return np.log(forecast) + actual / forecast


def annual_vol_from_rv(rv: float) -> float:
    return float(np.sqrt(TRADING_DAYS * max(float(rv), EPS)))


def stable_logsumexp(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    maximum = np.max(values)
    return float(maximum + np.log(np.sum(np.exp(values - maximum))))


def newey_west_se_of_mean(values: Iterable[float], lag: Optional[int] = None) -> Tuple[float, int]:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n <= 1:
        return np.nan, 0
    if lag is None:
        lag = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    centered = x - np.mean(x)
    long_run_var = np.sum(centered ** 2) / n
    for ell in range(1, lag + 1):
        gamma = np.sum(centered[ell:] * centered[:-ell]) / n
        long_run_var += 2.0 * (1.0 - ell / (lag + 1.0)) * gamma
    return float(np.sqrt(max(long_run_var, 0.0) / n)), lag


def normal_pvalue_two_sided(statistic: float) -> float:
    if not np.isfinite(statistic):
        return np.nan
    if SCIPY_AVAILABLE:
        return float(2.0 * (1.0 - scipy_stats.norm.cdf(abs(statistic))))
    return float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(statistic) / math.sqrt(2.0)))))


def normal_pvalue_upper(statistic: float) -> float:
    if not np.isfinite(statistic):
        return np.nan
    if SCIPY_AVAILABLE:
        return float(1.0 - scipy_stats.norm.cdf(statistic))
    return float(1.0 - 0.5 * (1.0 + math.erf(statistic / math.sqrt(2.0))))


def past_only_rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    past = series.shift(1)
    mean = past.rolling(window, min_periods=window).mean()
    std = past.rolling(window, min_periods=window).std()
    return (series - mean) / std.replace(0.0, np.nan)


def extract_yfinance_single_ticker(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError(f"Yahoo Finance returned no observations for {ticker}.")
    if not isinstance(raw.columns, pd.MultiIndex):
        return raw.copy()
    if ticker in raw.columns.get_level_values(-1):
        return raw.xs(ticker, axis=1, level=-1).copy()
    if ticker in raw.columns.get_level_values(0):
        return raw.xs(ticker, axis=1, level=0).copy()
    for level in range(raw.columns.nlevels):
        if len(raw.columns.get_level_values(level).unique()) == 1:
            return raw.droplevel(level, axis=1).copy()
    raise ValueError(f"Could not extract {ticker} from yfinance MultiIndex columns.")


# =============================================================================
# 3. Data download and GPR support
# =============================================================================


def download_gold_ohlc(cfg: Config) -> pd.DataFrame:
    if yf is None:
        raise ImportError("Install yfinance: pip install yfinance")
    spec = cfg.gold_spec
    ticker = str(spec["ticker"])
    log_message(cfg, f"Downloading {ticker} ({spec['label']}) from Yahoo Finance...")
    raw = yf.download(
        ticker,
        start=cfg.start_date,
        end=cfg.end_date,
        auto_adjust=bool(spec["auto_adjust"]),
        repair=True,
        progress=False,
        multi_level_index=True,
    )
    raw = extract_yfinance_single_ticker(raw, ticker)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw.sort_index()
    required = ["Open", "High", "Low", "Close"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Missing OHLC fields for {ticker}: {missing}")
    out = raw[required].apply(pd.to_numeric, errors="coerce").rename(
        columns={col: f"Gold_{col}" for col in required}
    )
    out["Gold_Ticker"] = ticker
    out["Gold_Label"] = str(spec["label"])
    out.index.name = "Date"
    return out.dropna(subset=["Gold_Open", "Gold_High", "Gold_Low", "Gold_Close"])


def download_dxy(cfg: Config) -> pd.DataFrame:
    if yf is None:
        raise ImportError("Install yfinance: pip install yfinance")
    ticker = "DX-Y.NYB"
    log_message(cfg, f"Downloading {ticker} from Yahoo Finance...")
    raw = yf.download(
        ticker,
        start=cfg.start_date,
        end=cfg.end_date,
        auto_adjust=False,
        repair=True,
        progress=False,
        multi_level_index=True,
    )
    raw = extract_yfinance_single_ticker(raw, ticker)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw.sort_index()
    if "Close" not in raw.columns:
        raise ValueError("DXY download has no Close column.")
    return pd.DataFrame({"DXY": pd.to_numeric(raw["Close"], errors="coerce")}, index=raw.index)


def download_fred_macro(cfg: Config) -> pd.DataFrame:
    if pdr is None:
        raise ImportError("Install pandas_datareader: pip install pandas_datareader")
    series = {"VIX": "VIXCLS", "TIPS_10Y": "DFII10", "RF_3M": "DGS3MO"}
    log_message(cfg, "Downloading VIX, 10-year TIPS real yield, and 3-month Treasury yield from FRED...")
    data = pdr.DataReader(list(series.values()), "fred", cfg.start_date, cfg.end_date)
    data.columns = list(series.keys())
    data.index = pd.to_datetime(data.index).tz_localize(None)
    data.index.name = "Date"
    return data.sort_index()


def _normalise_column_name(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _parse_monthly_dates(values: pd.Series) -> pd.DatetimeIndex:
    s = values.copy()
    if pd.api.types.is_numeric_dtype(s):
        as_text = s.dropna().astype(int).astype(str)
        if len(as_text) and as_text.str.len().mode().iloc[0] == 6:
            parsed = pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m", errors="coerce")
            return pd.DatetimeIndex(parsed)
    return pd.DatetimeIndex(pd.to_datetime(s, errors="coerce"))


def _read_gpr_bytes(content: bytes, source_name: str) -> pd.DataFrame:
    suffix = Path(source_name.split("?")[0]).suffix.lower()
    buffer = io.BytesIO(content)
    if suffix == ".csv":
        return pd.read_csv(buffer)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(buffer)
    try:
        return pd.read_excel(buffer)
    except Exception:
        buffer.seek(0)
        return pd.read_csv(buffer)


def _discover_official_gpr_url(page_url: str) -> str:
    if not REQUESTS_AVAILABLE:
        raise RuntimeError("Install requests and beautifulsoup4 to auto-discover GPR data.")
    response = requests.get(page_url, timeout=60)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    candidates: List[str] = []
    for link in soup.find_all("a", href=True):
        href = str(link["href"])
        low = href.lower()
        if any(low.endswith(ext) for ext in (".xlsx", ".xls", ".csv")) and "gpr" in low:
            if "country" not in low:
                candidates.append(urljoin(page_url, href))
    if not candidates:
        raise RuntimeError(
            "Could not discover the official monthly GPR file. Supply --gpr-file or --gpr-url."
        )
    monthly = [url for url in candidates if "month" in url.lower()]
    return monthly[0] if monthly else candidates[0]


def load_monthly_gpr(cfg: Config) -> Optional[pd.Series]:
    if not cfg.run_gpr:
        return None
    source_label: str
    if cfg.gpr_file:
        source_label = cfg.gpr_file
        path = Path(cfg.gpr_file)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() == ".csv":
            raw = pd.read_csv(path)
        else:
            raw = pd.read_excel(path)
    else:
        if not REQUESTS_AVAILABLE:
            raise RuntimeError("Install requests/beautifulsoup4 or supply a local --gpr-file.")
        data_url = cfg.gpr_url or _discover_official_gpr_url(cfg.gpr_page_url)
        source_label = data_url
        response = requests.get(data_url, timeout=60)
        response.raise_for_status()
        raw = _read_gpr_bytes(response.content, data_url)

    if raw.empty:
        raise ValueError("GPR data file is empty.")

    normalised = {_normalise_column_name(col): col for col in raw.columns}
    date_col = None
    for candidate in ("date", "month", "monthyear", "yearmonth", "yyyymm"):
        if candidate in normalised:
            date_col = normalised[candidate]
            break
    if date_col is None:
        date_col = raw.columns[0]

    gpr_col = None
    exact = [key for key in normalised if key in {"gpr", "gprc", "gprindex"}]
    if exact:
        gpr_col = normalised[exact[0]]
    else:
        possible = [
            original for key, original in normalised.items()
            if "gpr" in key and not any(excluded in key for excluded in ("threat", "act", "country"))
        ]
        if possible:
            gpr_col = possible[0]
    if gpr_col is None:
        raise ValueError(f"Could not identify aggregate GPR column. Columns: {list(raw.columns)}")

    dates = _parse_monthly_dates(raw[date_col])
    values = pd.to_numeric(raw[gpr_col], errors="coerce")
    monthly = pd.Series(values.values, index=dates, name="GPR").dropna().sort_index()
    monthly = monthly[~monthly.index.duplicated(keep="last")]
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    monthly.attrs["source"] = source_label
    return monthly


def download_and_merge_raw_data(cfg: Config) -> pd.DataFrame:
    gold = download_gold_ohlc(cfg)
    dxy = download_dxy(cfg)
    fred = download_fred_macro(cfg)
    data = gold.join(dxy, how="left").join(fred, how="left")
    predictor_cols = ["DXY", "VIX", "TIPS_10Y", "RF_3M"]
    data[predictor_cols] = data[predictor_cols].ffill()
    data = data.dropna(subset=["Gold_Open", "Gold_High", "Gold_Low", "Gold_Close", *predictor_cols])
    data = data[data.index.dayofweek < 5].sort_index()

    gpr_monthly = load_monthly_gpr(cfg)
    if gpr_monthly is not None:
        # Conservative availability: previous completed calendar month's reading.
        month_key = data.index.to_period("M").to_timestamp("M")
        mapping = gpr_monthly.shift(1)
        data["GPR_lag1m"] = pd.Series(month_key, index=data.index).map(mapping)
        data["GPR_lag1m"] = data["GPR_lag1m"].ffill()
    return data


# =============================================================================
# 4. Realised variance, risk alignment, and model rows
# =============================================================================


def construct_realised_variance(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if cfg.vol_proxy not in SUPPORTED_VOL_PROXIES:
        raise ValueError(f"vol_proxy must be one of {SUPPORTED_VOL_PROXIES}")
    out = raw.copy().sort_index()
    open_ = out["Gold_Open"].astype(float)
    high = out["Gold_High"].astype(float)
    low = out["Gold_Low"].astype(float)
    close = out["Gold_Close"].astype(float)
    prev_close = close.shift(1)

    out["gold_log_return"] = np.log(close / prev_close)
    out["gold_simple_return"] = close / prev_close - 1.0
    out["overnight_log_return"] = np.log(open_ / prev_close)
    out["intraday_log_return"] = np.log(close / open_)

    out["RV_close_to_close"] = out["gold_log_return"] ** 2
    out["RV_parkinson"] = (np.log(high / low) ** 2) / (4.0 * np.log(2.0))

    log_h_o = np.log(high / open_)
    log_h_c = np.log(high / close)
    log_l_o = np.log(low / open_)
    log_l_c = np.log(low / close)
    out["RV_rogers_satchell"] = log_h_o * log_h_c + log_l_o * log_l_c
    out["RV_rogers_satchell"] = out["RV_rogers_satchell"].clip(lower=0.0)

    out["RV_overnight_rs"] = out["overnight_log_return"] ** 2 + out["RV_rogers_satchell"]
    out["RV_overnight_parkinson"] = out["overnight_log_return"] ** 2 + out["RV_parkinson"]

    proxy_map = {
        "overnight_rs": "RV_overnight_rs",
        "overnight_parkinson": "RV_overnight_parkinson",
        "close_to_close": "RV_close_to_close",
        "parkinson": "RV_parkinson",
    }
    out["RV"] = out[proxy_map[cfg.vol_proxy]].clip(lower=EPS)
    out["log_RV"] = np.log(out["RV"])

    out["DXY_return"] = np.log(out["DXY"] / out["DXY"].shift(1))
    out["TIPS_10Y_change"] = out["TIPS_10Y"].diff()
    out["rf_daily"] = (1.0 + out["RF_3M"] / 100.0) ** (1.0 / TRADING_DAYS) - 1.0

    # Row t is the holding period C_{t-1} -> C_t. All predictors are known no later
    # than the preceding close under the academic end-of-day convention.
    out["RV_lag1"] = out["RV"].shift(1)
    out["RV_W_lag"] = out["RV"].shift(1).rolling(5, min_periods=5).mean()
    out["RV_M_lag"] = out["RV"].shift(1).rolling(22, min_periods=22).mean()
    out["log_RV_D"] = np.log(out["RV_lag1"].clip(lower=EPS))
    out["log_RV_W"] = np.log(out["RV_W_lag"].clip(lower=EPS))
    out["log_RV_M"] = np.log(out["RV_M_lag"].clip(lower=EPS))

    out["VIX_signal"] = out["VIX"].shift(1)
    out["DXY_return_signal"] = out["DXY_return"].shift(1)
    out["TIPS_change_signal"] = out["TIPS_10Y_change"].shift(1)
    if "GPR_lag1m" in out.columns:
        out["GPR_signal"] = out["GPR_lag1m"].shift(1)

    out["target"] = out["log_RV"]
    out["holding_return"] = out["gold_simple_return"]
    out["signal_date"] = pd.Series(out.index, index=out.index).shift(1)

    required = [
        "target", "RV", "log_RV_D", "log_RV_W", "log_RV_M",
        "VIX_signal", "DXY_return_signal", "TIPS_change_signal",
        "holding_return", "rf_daily", "signal_date",
    ]
    out = out.dropna(subset=required)
    return out


def make_risk_proxy_alignment_table(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    proxies = {
        "overnight_rs": "RV_overnight_rs",
        "overnight_parkinson": "RV_overnight_parkinson",
        "close_to_close": "RV_close_to_close",
        "parkinson": "RV_parkinson",
    }
    actual = data["RV_close_to_close"].clip(lower=EPS)
    rows = []
    for name, col in proxies.items():
        if col not in data.columns:
            continue
        proxy = data[col].clip(lower=EPS)
        common = pd.concat([actual, proxy], axis=1).dropna()
        common.columns = ["actual", "proxy"]
        rows.append({
            "Proxy": name,
            "N": len(common),
            "Mean_Daily_RV": common["proxy"].mean(),
            "Mean_Ratio_to_CloseToClose": common["proxy"].mean() / common["actual"].mean(),
            "Correlation_with_CloseToClose_RV": common.corr().iloc[0, 1],
            "Correlation_Log_RV": np.corrcoef(
                np.log(common["actual"].clip(lower=EPS)),
                np.log(common["proxy"].clip(lower=EPS)),
            )[0, 1],
            "Mean_22D_Annualised_Vol": np.sqrt(
                TRADING_DAYS * common["proxy"].rolling(22).mean()
            ).mean(),
        })
    table = pd.DataFrame(rows)
    save_csv(table, cfg.analysis_dir / "risk_proxy_alignment.csv", index=False)
    return table


def construct_model_data(data: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    cols = [
        "target", "RV", "log_RV", "log_RV_D", "log_RV_W", "log_RV_M",
        "VIX_signal", "DXY_return_signal", "TIPS_change_signal",
        "holding_return", "rf_daily", "signal_date", "RV_close_to_close",
    ]
    if "GPR_signal" in data.columns:
        cols.append("GPR_signal")
    model = data[cols].dropna(subset=[c for c in cols if c != "GPR_signal"]).copy()

    raw_predictors = [
        "log_RV_D", "log_RV_W", "log_RV_M",
        "VIX_signal", "DXY_return_signal", "TIPS_change_signal",
    ]
    if "GPR_signal" in model.columns:
        raw_predictors.append("GPR_signal")

    for col in raw_predictors:
        model[f"z_{col}"] = past_only_rolling_zscore(model[col], cfg.rolling_z_window)

    required_z = [f"z_{col}" for col in raw_predictors[:6]]
    model = model.dropna(subset=required_z)
    save_csv(model, cfg.model_dir / "model_data_after_past_only_standardisation.csv")

    macro_candidates = [
        ("VIX", "z_VIX_signal"),
        ("DXYRET", "z_DXY_return_signal"),
        ("TIPSCHG", "z_TIPS_change_signal"),
    ]
    return model, macro_candidates


def define_model_space(
    macro_candidates: Sequence[Tuple[str, str]], cfg: Config
) -> Tuple[List[str], List[str], List[List[str]], List[str], List[List[str]]]:
    har_vars = ["z_log_RV_D", "z_log_RV_W", "z_log_RV_M"]
    har_macro_vars = har_vars + [variable for _, variable in macro_candidates]
    model_vars: List[List[str]] = []
    model_names: List[str] = []
    labels_all: List[List[str]] = []
    for number in range(len(macro_candidates) + 1):
        for combo in itertools.combinations(macro_candidates, number):
            labels = [label for label, _ in combo]
            variables = [variable for _, variable in combo]
            model_names.append("HAR" if not labels else "HAR_" + "_".join(labels))
            model_vars.append(har_vars + variables)
            labels_all.append(labels)
    specification = pd.DataFrame({
        "Model": model_names,
        "Macro_Groups": [",".join(x) if x else "None" for x in labels_all],
        "Variables": [",".join(x) for x in model_vars],
    })
    save_csv(specification, cfg.model_dir / "dma_candidate_model_specification.csv", index=False)
    return har_vars, har_macro_vars, model_vars, model_names, labels_all


# =============================================================================
# 5. Forecasting models
# =============================================================================


def forecast_row(
    index_value: pd.Timestamp,
    actual_log_rv: float,
    forecast_log_rv: float,
    error_var: Optional[float] = None,
    extra: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    forecast_rv = float(np.exp(np.clip(forecast_log_rv, math.log(EPS), math.log(100.0))))
    row: Dict[str, object] = {
        "holding_date": index_value,
        "actual_log_RV": float(actual_log_rv),
        "forecast_log_RV": float(forecast_log_rv),
        "actual_RV": float(np.exp(actual_log_rv)),
        "forecast_RV": forecast_rv,
        "forecast_ann_vol": annual_vol_from_rv(forecast_rv),
    }
    if error_var is not None:
        row["log_error_variance"] = float(error_var)
    if extra:
        row.update(dict(extra))
    return row


def run_rolling_historical_mean(model: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    y = model["target"].to_numpy(float)
    rows = []
    w = cfg.rolling_estimation_window
    for i in range(w, len(model)):
        yhat = float(np.mean(y[i - w:i]))
        rows.append(forecast_row(model.index[i], y[i], yhat))
    return pd.DataFrame(rows).set_index("holding_date")


def run_random_walk(model: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    w = cfg.rolling_estimation_window
    for i in range(w, len(model)):
        yhat = float(model["log_RV_D"].iloc[i])
        rows.append(forecast_row(model.index[i], model["target"].iloc[i], yhat))
    return pd.DataFrame(rows).set_index("holding_date")


def run_ewma(model: pd.DataFrame, cfg: Config, lambda_: float) -> pd.DataFrame:
    rv = model["RV"].to_numpy(float)
    y = model["target"].to_numpy(float)
    w = cfg.rolling_estimation_window
    state = float(np.mean(rv[:w]))
    rows = []
    for i in range(w, len(model)):
        # State contains information through i-1 only.
        forecast_rv = max(state, EPS)
        rows.append(forecast_row(
            model.index[i], y[i], float(np.log(forecast_rv)),
            extra={"ewma_lambda": lambda_},
        ))
        state = lambda_ * state + (1.0 - lambda_) * max(float(rv[i]), EPS)
    return pd.DataFrame(rows).set_index("holding_date")


def run_rolling_ols(
    model: pd.DataFrame,
    x_cols: Sequence[str],
    cfg: Config,
    rolling_window: Optional[int] = None,
) -> pd.DataFrame:
    w = rolling_window or cfg.rolling_estimation_window
    y = model["target"].to_numpy(float)
    rows = []
    error_state: Optional[float] = None
    for i in range(w, len(model)):
        train = model.iloc[i - w:i]
        x_train = add_constant(train[list(x_cols)].to_numpy(float))
        y_train = train["target"].to_numpy(float)
        beta = fit_ridge_ols(x_train, y_train, cfg.ridge)
        residuals = y_train - x_train @ beta
        residual_var = max(float(np.var(residuals)), EPS)
        error_state = residual_var if error_state is None else (
            cfg.dma_kappa * error_state + (1.0 - cfg.dma_kappa) * residual_var
        )
        x_now = np.r_[1.0, model[list(x_cols)].iloc[i].to_numpy(float)]
        yhat = float(x_now @ beta)
        rows.append(forecast_row(
            model.index[i], y[i], yhat, error_state,
            extra={
                "rolling_train_start": train.index[0],
                "rolling_train_end": train.index[-1],
            },
        ))
    return pd.DataFrame(rows).set_index("holding_date")


def initialise_kalman(y: np.ndarray, x: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray, float]:
    beta = fit_ridge_ols(x, y, cfg.ridge)
    residuals = y - x @ beta
    variance = max(float(np.var(residuals)), EPS)
    penalty = cfg.ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    covariance = variance * np.linalg.pinv(x.T @ x + penalty) + 1e-6 * np.eye(x.shape[1])
    return beta, covariance, variance


def dma_predictive_probabilities(posterior: np.ndarray, alpha: float) -> np.ndarray:
    log_prior = alpha * np.log(np.clip(posterior, 1e-300, None))
    return np.exp(log_prior - stable_logsumexp(log_prior))


def dma_predict(
    model: pd.DataFrame,
    row: int,
    model_vars: Sequence[Sequence[str]],
    betas: Sequence[np.ndarray],
    covariances: Sequence[np.ndarray],
    observation_variances: np.ndarray,
    posterior: np.ndarray,
    cfg: Config,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    predictive = dma_predictive_probabilities(posterior, cfg.dma_alpha)
    model_forecasts = np.zeros(len(model_vars))
    forecast_variances = np.zeros(len(model_vars))
    for k, variables in enumerate(model_vars):
        x_now = np.r_[1.0, model[list(variables)].iloc[row].to_numpy(float)]
        prior_covariance = covariances[k] / cfg.dma_lambda
        model_forecasts[k] = float(x_now @ betas[k])
        forecast_variances[k] = max(
            float(x_now @ prior_covariance @ x_now.T + observation_variances[k]), EPS
        )
    forecast = float(np.sum(predictive * model_forecasts))
    return forecast, predictive, model_forecasts, forecast_variances


def dma_update(
    model: pd.DataFrame,
    row: int,
    model_vars: Sequence[Sequence[str]],
    betas: List[np.ndarray],
    covariances: List[np.ndarray],
    observation_variances: np.ndarray,
    predictive: np.ndarray,
    model_forecasts: np.ndarray,
    forecast_variances: np.ndarray,
    cfg: Config,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    actual = float(model["target"].iloc[row])
    errors = actual - model_forecasts
    log_likelihoods = -0.5 * (
        np.log(2.0 * np.pi * forecast_variances) + (errors ** 2) / forecast_variances
    )
    log_unnormalised = np.log(np.clip(predictive, 1e-300, None)) + log_likelihoods
    posterior = np.exp(log_unnormalised - stable_logsumexp(log_unnormalised))

    for k, variables in enumerate(model_vars):
        x_col = np.r_[1.0, model[list(variables)].iloc[row].to_numpy(float)].reshape(-1, 1)
        prior_covariance = covariances[k] / cfg.dma_lambda
        gain = (prior_covariance @ x_col) / forecast_variances[k]
        betas[k] = betas[k] + gain.flatten() * errors[k]
        covariances[k] = (np.eye(len(betas[k])) - gain @ x_col.T) @ prior_covariance
        covariances[k] = 0.5 * (covariances[k] + covariances[k].T)
        covariances[k] += EPS * np.eye(covariances[k].shape[0])
        observation_variances[k] = max(
            cfg.dma_kappa * observation_variances[k]
            + (1.0 - cfg.dma_kappa) * errors[k] ** 2,
            EPS,
        )
    return betas, covariances, observation_variances, posterior


def run_rolling_dma(
    model: pd.DataFrame,
    model_vars: Sequence[Sequence[str]],
    model_names: Sequence[str],
    cfg: Config,
    rolling_window: Optional[int] = None,
) -> pd.DataFrame:
    w = rolling_window or cfg.rolling_estimation_window
    init = min(cfg.dma_filter_init_window, max(126, w // 3))
    if w <= init + 5:
        raise ValueError("DMA rolling window must exceed initialisation window.")
    rows: List[Dict[str, object]] = []
    total = len(model) - w
    log_message(cfg, f"Rolling reinitialised DMA: {total} forecasts")

    for count, i in enumerate(range(w, len(model)), start=1):
        if cfg.verbose and count % 250 == 0:
            print(f"  DMA {count}/{total}", flush=True)
        start = i - w
        init_end = start + init
        betas: List[np.ndarray] = []
        covariances: List[np.ndarray] = []
        observation_variances: List[float] = []
        for variables in model_vars:
            x_init = add_constant(model[list(variables)].iloc[start:init_end].to_numpy(float))
            y_init = model["target"].iloc[start:init_end].to_numpy(float)
            beta, covariance, variance = initialise_kalman(y_init, x_init, cfg)
            betas.append(beta)
            covariances.append(covariance)
            observation_variances.append(variance)
        obs_vars = np.asarray(observation_variances, dtype=float)
        posterior = np.ones(len(model_vars), dtype=float) / len(model_vars)

        for j in range(init_end, i):
            _, predictive, model_fc, forecast_var = dma_predict(
                model, j, model_vars, betas, covariances, obs_vars, posterior, cfg
            )
            betas, covariances, obs_vars, posterior = dma_update(
                model, j, model_vars, betas, covariances, obs_vars,
                predictive, model_fc, forecast_var, cfg,
            )

        yhat, predictive, model_fc, forecast_var = dma_predict(
            model, i, model_vars, betas, covariances, obs_vars, posterior, cfg
        )
        actual = float(model["target"].iloc[i])

        # Updated posterior is diagnostic only; it is not used to form the forecast.
        _, _, _, posterior_updated = dma_update(
            model, i, model_vars,
            [b.copy() for b in betas],
            [p.copy() for p in covariances],
            obs_vars.copy(),
            predictive.copy(),
            model_fc.copy(),
            forecast_var.copy(),
            cfg,
        )

        row = forecast_row(
            model.index[i], actual, yhat,
            extra={
                "rolling_train_start": model.index[start],
                "rolling_train_end": model.index[i - 1],
            },
        )
        for k, name in enumerate(model_names):
            row[f"prob_predictive_{name}"] = float(predictive[k])
            row[f"prob_posterior_updated_{name}"] = float(posterior_updated[k])
            row[f"model_forecast_{name}"] = float(model_fc[k])
            row[f"model_forecast_variance_{name}"] = float(forecast_var[k])
        rows.append(row)
    return pd.DataFrame(rows).set_index("holding_date")


# =============================================================================
# 6. Forecast comparison, smearing, and tests
# =============================================================================


def compute_forecast_metrics(result: pd.DataFrame) -> Dict[str, object]:
    d = result.dropna(subset=["actual_log_RV", "forecast_log_RV", "actual_RV", "forecast_RV"])
    return {
        "MSPE_log": np.mean((d["actual_log_RV"] - d["forecast_log_RV"]) ** 2),
        "MAE_log": np.mean(np.abs(d["actual_log_RV"] - d["forecast_log_RV"])),
        "QLIKE": np.mean(qlike_loss(d["actual_RV"], d["forecast_RV"])),
        "Bias_log": np.mean(d["forecast_log_RV"] - d["actual_log_RV"]),
        "N_OOS": len(d),
        "Start": d.index.min(),
        "End": d.index.max(),
    }


def build_forecast_comparison(results: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    common = reduce(lambda a, b: a.intersection(b), [frame.index for frame in results.values()])
    first = next(iter(results.values()))
    out = pd.DataFrame(index=common)
    out["actual_RV"] = first.loc[common, "actual_RV"]
    out["actual_log_RV"] = first.loc[common, "actual_log_RV"]
    for name, frame in results.items():
        out[f"{name}_log_forecast"] = frame.loc[common, "forecast_log_RV"]
        out[f"{name}_RV_forecast"] = frame.loc[common, "forecast_RV"]
        out[f"{name}_vol_ann"] = frame.loc[common, "forecast_ann_vol"]
    return out


def apply_past_only_smearing(
    comparison: pd.DataFrame, cfg: Config, models: Optional[Sequence[str]] = None,
    window: Optional[int] = None,
) -> pd.DataFrame:
    out = comparison.copy().sort_index()
    selected = list(models or cfg.smearing_models)
    smearing_window = window or cfg.smearing_window
    for name in selected:
        log_col = f"{name}_log_forecast"
        rv_col = f"{name}_RV_forecast"
        if log_col not in out or rv_col not in out:
            continue
        errors = out["actual_log_RV"] - out[log_col]
        factor = (
            np.exp(errors)
            .shift(1)
            .rolling(smearing_window, min_periods=min(cfg.smearing_min_periods, smearing_window))
            .mean()
        )
        out[f"{name}_smearing_factor"] = factor
        out[f"{name}_RV_forecast_smear"] = out[rv_col] * factor
        out[f"{name}_vol_ann_smear"] = np.sqrt(
            TRADING_DAYS * out[f"{name}_RV_forecast_smear"].clip(lower=EPS)
        )
    return out


def smearing_calibration_table(comparison: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for name in cfg.smearing_models:
        needed = [
            "actual_RV", f"{name}_RV_forecast", f"{name}_RV_forecast_smear",
            f"{name}_smearing_factor",
        ]
        if any(col not in comparison for col in needed):
            continue
        d = comparison[needed].dropna()
        rows.append({
            "Model": name,
            "N_Common": len(d),
            "Direct_QLIKE": np.mean(qlike_loss(d["actual_RV"], d[f"{name}_RV_forecast"])),
            "Smearing_QLIKE": np.mean(qlike_loss(d["actual_RV"], d[f"{name}_RV_forecast_smear"])),
            "Direct_RV_Bias": np.mean(d[f"{name}_RV_forecast"] - d["actual_RV"]),
            "Smearing_RV_Bias": np.mean(d[f"{name}_RV_forecast_smear"] - d["actual_RV"]),
            "Median_Smearing_Factor": d[f"{name}_smearing_factor"].median(),
            "Mean_Smearing_Factor": d[f"{name}_smearing_factor"].mean(),
        })
    return pd.DataFrame(rows)


def clark_west_test(smaller: pd.DataFrame, larger: pd.DataFrame, label: str) -> Dict[str, object]:
    idx = smaller.index.intersection(larger.index)
    actual = smaller.loc[idx, "actual_log_RV"]
    small_fc = smaller.loc[idx, "forecast_log_RV"]
    large_fc = larger.loc[idx, "forecast_log_RV"]
    e_small = actual - small_fc
    e_large = actual - large_fc
    adjusted = e_small ** 2 - (e_large ** 2 - (small_fc - large_fc) ** 2)
    se, lag = newey_west_se_of_mean(adjusted)
    statistic = adjusted.mean() / se if se > 0 else np.nan
    return {
        "Test": "Clark-West",
        "Comparison": label,
        "Mean_Adjusted_Difference": adjusted.mean(),
        "Statistic": statistic,
        "P_Value_One_Sided": normal_pvalue_upper(statistic),
        "NW_Lag": lag,
    }


def dm_qlike_test(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> Dict[str, object]:
    idx = a.index.intersection(b.index)
    loss_a = qlike_loss(a.loc[idx, "actual_RV"], a.loc[idx, "forecast_RV"])
    loss_b = qlike_loss(b.loc[idx, "actual_RV"], b.loc[idx, "forecast_RV"])
    difference = loss_a - loss_b
    se, lag = newey_west_se_of_mean(difference)
    statistic = np.mean(difference) / se if se > 0 else np.nan
    return {
        "Test": "DM_QLIKE",
        "Comparison": f"{name_a} vs {name_b}",
        "Mean_Loss_Difference_A_minus_B": np.mean(difference),
        "Statistic": statistic,
        "P_Value_Two_Sided": normal_pvalue_two_sided(statistic),
        "P_Value_One_Sided_B_Lower_Loss": normal_pvalue_upper(statistic),
        "NW_Lag": lag,
    }


# =============================================================================
# 7. Correct self-financing portfolio engine
# =============================================================================


def compute_stress_cost_rate(vix_signal: pd.Series, cfg: Config) -> pd.Series:
    threshold = (
        vix_signal.shift(1)
        .rolling(cfg.rolling_stress_window, min_periods=cfg.min_stress_window)
        .quantile(cfg.stress_quantile)
    )
    stress = (vix_signal >= threshold).fillna(False)
    return cfg.base_trading_cost + cfg.stress_trading_cost_addon * stress.astype(float)


def choose_executed_weight(
    target: float,
    pretrade: float,
    policy: str,
    parameter: Optional[float],
    period_number: int,
) -> float:
    if policy == "full_rebalance":
        return target
    if policy == "initial_only":
        return target if period_number == 0 else pretrade
    if policy == "no_trade_band":
        band = float(parameter or 0.0)
        return target if abs(target - pretrade) >= band else pretrade
    if policy == "turnover_cap":
        cap = float(parameter or 0.0)
        return pretrade + float(np.clip(target - pretrade, -cap, cap))
    raise ValueError(f"Unknown portfolio policy={policy}")


def simulate_self_financing_portfolio(
    period_data: pd.DataFrame,
    target_weight: pd.Series,
    cfg: Config,
    strategy_name: str,
    policy: str = "full_rebalance",
    policy_parameter: Optional[float] = None,
    cost_mode: str = "stress_adjusted",
    constant_cost_bps: Optional[float] = None,
    market_impact_coefficient: float = 0.0,
) -> pd.DataFrame:
    required = ["asset_return", "cash_return", "VIX_signal"]
    missing = [col for col in required if col not in period_data]
    if missing:
        raise ValueError(f"Portfolio input missing columns: {missing}")
    d = period_data.copy().sort_index()
    targets = pd.Series(target_weight, index=d.index, dtype=float).clip(cfg.min_weight, cfg.max_weight)
    stress_cost = compute_stress_cost_rate(d["VIX_signal"], cfg)

    rows = []
    pretrade_weight = 0.0
    cumulative_wealth = 1.0
    for period_number, date in enumerate(d.index):
        target = float(targets.loc[date])
        executed = choose_executed_weight(target, pretrade_weight, policy, policy_parameter, period_number)
        executed = float(np.clip(executed, cfg.min_weight, cfg.max_weight))
        turnover = abs(executed - pretrade_weight)

        if constant_cost_bps is not None:
            linear_rate = float(constant_cost_bps) / 10000.0
        elif cost_mode == "frictionless":
            linear_rate = 0.0
        else:
            linear_rate = float(stress_cost.loc[date])
        linear_cost = turnover * linear_rate
        impact_cost = float(market_impact_coefficient) * turnover ** 2
        total_cost = min(linear_cost + impact_cost, 0.99)

        asset_return = float(d.loc[date, "asset_return"])
        cash_return = float(d.loc[date, "cash_return"])
        gross_factor = executed * (1.0 + asset_return) + (1.0 - executed) * (1.0 + cash_return)
        if gross_factor <= 0.0:
            raise ValueError(f"Non-positive portfolio gross factor on {date}: {gross_factor}")
        gross_return = gross_factor - 1.0
        net_factor = (1.0 - total_cost) * gross_factor
        net_return = net_factor - 1.0
        cumulative_wealth *= net_factor

        end_weight = executed * (1.0 + asset_return) / gross_factor
        end_weight = float(np.clip(end_weight, 0.0, 1.0))

        rows.append({
            "Date": date,
            "Strategy": strategy_name,
            "Target_Weight": target,
            "Pretrade_Weight": pretrade_weight,
            "Executed_Weight": executed,
            "End_Weight": end_weight,
            "Turnover": turnover,
            "Linear_Cost_Rate": linear_rate,
            "Linear_Trading_Cost": linear_cost,
            "Market_Impact_Cost": impact_cost,
            "Total_Trading_Cost": total_cost,
            "Asset_Return": asset_return,
            "Cash_Return": cash_return,
            "Gross_Return": gross_return,
            "Net_Return": net_return,
            "Wealth": cumulative_wealth,
            "Policy": policy,
            "Policy_Parameter": policy_parameter,
            "Cost_Mode": cost_mode,
        })
        pretrade_weight = end_weight
    return pd.DataFrame(rows).set_index("Date")


def crra_certainty_equivalent(returns: pd.Series, gamma: float) -> float:
    r = pd.Series(returns).dropna()
    gross = 1.0 + r
    if len(r) == 0 or (gross <= 0.0).any():
        return np.nan
    if gamma == 1.0:
        daily = np.exp(np.mean(np.log(gross))) - 1.0
    else:
        daily = np.mean(gross ** (1.0 - gamma)) ** (1.0 / (1.0 - gamma)) - 1.0
    return float((1.0 + daily) ** TRADING_DAYS - 1.0)


def compute_portfolio_performance(
    portfolio: pd.DataFrame, cfg: Config, target_vol: Optional[float] = None
) -> Dict[str, object]:
    r = portfolio["Net_Return"].dropna()
    rf = portfolio["Cash_Return"].reindex(r.index).dropna()
    idx = r.index.intersection(rf.index)
    r = r.loc[idx]
    rf = rf.loc[idx]
    if len(r) == 0:
        return {"N_Days": 0}
    annual_return_arithmetic = r.mean() * TRADING_DAYS
    annual_return_geometric = (1.0 + r).prod() ** (TRADING_DAYS / len(r)) - 1.0
    annual_volatility = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = (
        (r.mean() - rf.mean()) * TRADING_DAYS / annual_volatility
        if annual_volatility > 0.0 else np.nan
    )
    wealth = (1.0 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    rolling_vol = r.rolling(22).std() * np.sqrt(TRADING_DAYS)
    target = cfg.target_vol if target_vol is None else target_vol
    return {
        "Ann_Return_Arithmetic": annual_return_arithmetic,
        "Ann_Return_Geometric": annual_return_geometric,
        "Ann_Volatility": annual_volatility,
        "Sharpe": sharpe,
        "Max_Drawdown": drawdown.min(),
        "Ann_Turnover": portfolio["Turnover"].mean() * TRADING_DAYS,
        "Average_Executed_Weight": portfolio["Executed_Weight"].mean(),
        "Median_Executed_Weight": portfolio["Executed_Weight"].median(),
        "Share_At_Upper_Cap": np.mean(np.isclose(portfolio["Executed_Weight"], cfg.max_weight)),
        "Share_At_Lower_Cap": np.mean(np.isclose(portfolio["Executed_Weight"], cfg.min_weight)),
        "Vol_Target_Tracking_RMSE_22D": np.sqrt(np.nanmean((rolling_vol - target) ** 2)),
        "Annualised_Trading_Cost": portfolio["Total_Trading_Cost"].mean() * TRADING_DAYS,
        "CRRA_CE_Gamma_3": crra_certainty_equivalent(r, 3.0),
        "CRRA_CE_Gamma_5": crra_certainty_equivalent(r, 5.0),
        "N_Days": len(r),
    }


def build_portfolio_input(
    model: pd.DataFrame, comparison: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    p = comparison.copy()
    p["asset_return"] = model["holding_return"].reindex(p.index)
    p["cash_return"] = model["rf_daily"].reindex(p.index)
    p["VIX_signal"] = model["VIX_signal"].reindex(p.index)
    past_rv = model["RV"].shift(1)
    p["RV22_vol_ann"] = np.sqrt(TRADING_DAYS * past_rv.rolling(22).mean()).reindex(p.index)
    p["signal_date"] = model["signal_date"].reindex(p.index)
    return p.dropna(subset=["asset_return", "cash_return", "VIX_signal", "RV22_vol_ann"])


def target_weight_from_vol(volatility: pd.Series, cfg: Config, target_vol: float) -> pd.DataFrame:
    vol = pd.Series(volatility).clip(lower=cfg.annual_vol_floor)
    unconstrained = target_vol / vol
    constrained = unconstrained.clip(cfg.min_weight, cfg.max_weight)
    return pd.DataFrame({
        "Forecast_Ann_Vol": vol,
        "Unconstrained_Weight": unconstrained,
        "Target_Weight": constrained,
    })


def strategy_volatility_columns(portfolio_input: pd.DataFrame) -> Dict[str, str]:
    columns = {
        "VT_22D_RealisedVol": "RV22_vol_ann",
        "VT_EWMA_0.94": "EWMA_0.94_vol_ann",
        "VT_HAR": "HAR_vol_ann",
        "VT_HAR_Macro": "HAR_Macro_vol_ann",
        "VT_DMA": "DMA_vol_ann",
    }
    if "HAR_Macro_GPR_vol_ann" in portfolio_input.columns:
        columns["VT_HAR_Macro_GPR"] = "HAR_Macro_GPR_vol_ann"
    for name in ("HAR", "HAR_Macro", "DMA", "HAR_Macro_GPR"):
        smear = f"{name}_vol_ann_smear"
        if smear in portfolio_input.columns:
            columns[f"VT_{name}_Smearing"] = smear
    return {name: col for name, col in columns.items() if col in portfolio_input.columns}


def build_strategy_set(
    portfolio_input: pd.DataFrame,
    cfg: Config,
    target_vol: Optional[float] = None,
    cost_mode: str = "stress_adjusted",
    constant_cost_bps: Optional[float] = None,
    policy: str = "full_rebalance",
    policy_parameter: Optional[float] = None,
    market_impact_coefficient: float = 0.0,
    signal_delay: int = 0,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    target = cfg.target_vol if target_vol is None else target_vol
    strategies: Dict[str, pd.DataFrame] = {}
    diagnostics: List[pd.DataFrame] = []

    zero = pd.Series(0.0, index=portfolio_input.index)
    one = pd.Series(1.0, index=portfolio_input.index)
    half = pd.Series(0.5, index=portfolio_input.index)
    strategies["Cash_Only"] = simulate_self_financing_portfolio(
        portfolio_input, zero, cfg, "Cash_Only", policy="initial_only", cost_mode=cost_mode,
        constant_cost_bps=constant_cost_bps, market_impact_coefficient=market_impact_coefficient,
    )
    strategies["BuyHold_Gold"] = simulate_self_financing_portfolio(
        portfolio_input, one, cfg, "BuyHold_Gold", policy="initial_only", cost_mode=cost_mode,
        constant_cost_bps=constant_cost_bps, market_impact_coefficient=market_impact_coefficient,
    )
    strategies["Static_50_Gold"] = simulate_self_financing_portfolio(
        portfolio_input, half, cfg, "Static_50_Gold", policy="initial_only", cost_mode=cost_mode,
        constant_cost_bps=constant_cost_bps, market_impact_coefficient=market_impact_coefficient,
    )
    strategies["ConstantMix_50_Gold"] = simulate_self_financing_portfolio(
        portfolio_input, half, cfg, "ConstantMix_50_Gold", policy="full_rebalance", cost_mode=cost_mode,
        constant_cost_bps=constant_cost_bps, market_impact_coefficient=market_impact_coefficient,
    )

    for strategy, vol_col in strategy_volatility_columns(portfolio_input).items():
        weight_info = target_weight_from_vol(portfolio_input[vol_col], cfg, target)
        weights = weight_info["Target_Weight"].shift(signal_delay)
        valid = weights.notna()
        local_input = portfolio_input.loc[valid]
        weights = weights.loc[valid]
        local_policy = policy
        strategies[strategy] = simulate_self_financing_portfolio(
            local_input, weights, cfg, strategy,
            policy=local_policy,
            policy_parameter=policy_parameter,
            cost_mode=cost_mode,
            constant_cost_bps=constant_cost_bps,
            market_impact_coefficient=market_impact_coefficient,
        )
        diag = weight_info.loc[valid].copy()
        diag["Strategy"] = strategy
        diag["Target_Vol"] = target
        diag["Signal_Delay"] = signal_delay
        diag["Share_Unconstrained_Above_One"] = np.mean(diag["Unconstrained_Weight"] > 1.0)
        diagnostics.append(diag.reset_index(names="Date"))
    return strategies, pd.concat(diagnostics, ignore_index=True) if diagnostics else pd.DataFrame()


def evaluate_strategy_set(
    strategies: Mapping[str, pd.DataFrame], cfg: Config, implementation: str,
    target_vol: Optional[float] = None,
) -> pd.DataFrame:
    rows = []
    for name, portfolio in strategies.items():
        row = compute_portfolio_performance(portfolio, cfg, target_vol)
        row.update({"Strategy": name, "Implementation": implementation,
                    "Target_Vol": cfg.target_vol if target_vol is None else target_vol})
        rows.append(row)
    return pd.DataFrame(rows)


def implementation_shortfall_decomposition(
    paper: pd.DataFrame, implemented: pd.DataFrame, strategy_name: str,
    implementation_name: str,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    idx = paper.index.intersection(implemented.index)
    paper_return = paper.loc[idx, "Gross_Return"]
    implemented_gross = implemented.loc[idx, "Gross_Return"]
    implemented_net = implemented.loc[idx, "Net_Return"]
    opportunity = paper_return - implemented_gross
    cost_drag = implemented_gross - implemented_net
    total = paper_return - implemented_net
    daily = pd.DataFrame({
        "Paper_Return": paper_return,
        "Implemented_Gross_Return": implemented_gross,
        "Implemented_Net_Return": implemented_net,
        "Opportunity_Cost": opportunity,
        "Trading_Cost_Drag": cost_drag,
        "Total_Implementation_Shortfall": total,
    })
    summary = {
        "Strategy": strategy_name,
        "Implementation": implementation_name,
        "Annualised_Opportunity_Cost": opportunity.mean() * TRADING_DAYS,
        "Annualised_Trading_Cost_Drag": cost_drag.mean() * TRADING_DAYS,
        "Annualised_Total_Shortfall": total.mean() * TRADING_DAYS,
        "Cumulative_Opportunity_Cost": opportunity.sum(),
        "Cumulative_Trading_Cost_Drag": cost_drag.sum(),
        "Cumulative_Total_Shortfall": total.sum(),
        "N_Days": len(idx),
    }
    return daily, summary


# =============================================================================
# 8. Portfolio robustness and inference
# =============================================================================


def run_baseline_portfolios(
    portfolio_input: pd.DataFrame, cfg: Config
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, pd.DataFrame]], pd.DataFrame]:
    all_sets: Dict[str, Dict[str, pd.DataFrame]] = {}
    performance = []
    diagnostics = []
    for mode in ("frictionless", "stress_adjusted"):
        strategies, diag = build_strategy_set(portfolio_input, cfg, cost_mode=mode)
        all_sets[mode] = strategies
        performance.append(evaluate_strategy_set(strategies, cfg, mode))
        diag["Implementation"] = mode
        diagnostics.append(diag)
    return pd.concat(performance, ignore_index=True), all_sets, pd.concat(diagnostics, ignore_index=True)


def run_implementation_shortfall(
    strategy_sets: Mapping[str, Mapping[str, pd.DataFrame]], cfg: Config
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    paper = strategy_sets["frictionless"]
    real = strategy_sets["stress_adjusted"]
    summaries = []
    daily_all = []
    for name in paper:
        if name not in real:
            continue
        daily, summary = implementation_shortfall_decomposition(paper[name], real[name], name, "stress_adjusted")
        daily["Strategy"] = name
        daily_all.append(daily.reset_index(names="Date"))
        summaries.append(summary)
    return pd.DataFrame(summaries), pd.concat(daily_all, ignore_index=True)


def run_rebalancing_robustness(portfolio_input: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    paper_strategies, _ = build_strategy_set(
        portfolio_input, cfg, cost_mode="frictionless", policy="full_rebalance"
    )
    for policy, parameters in (
        ("no_trade_band", cfg.no_trade_bands),
        ("turnover_cap", cfg.turnover_caps),
    ):
        for parameter in parameters:
            strategies, _ = build_strategy_set(
                portfolio_input, cfg, cost_mode="stress_adjusted",
                policy=policy, policy_parameter=parameter,
            )
            table = evaluate_strategy_set(strategies, cfg, f"{policy}_{parameter}")
            table["Adjustment_Type"] = policy
            table["Adjustment_Parameter"] = parameter
            for row_number, strategy_name in enumerate(table["Strategy"]):
                if strategy_name not in paper_strategies or strategy_name not in strategies:
                    continue
                _, shortfall = implementation_shortfall_decomposition(
                    paper_strategies[strategy_name], strategies[strategy_name],
                    strategy_name, f"{policy}_{parameter}",
                )
                for key in (
                    "Annualised_Opportunity_Cost",
                    "Annualised_Trading_Cost_Drag",
                    "Annualised_Total_Shortfall",
                ):
                    table.loc[table.index[row_number], key] = shortfall[key]
            rows.append(table)
    return pd.concat(rows, ignore_index=True)


def run_target_volatility_sensitivity(portfolio_input: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for target in cfg.target_vol_variations:
        strategies, _ = build_strategy_set(
            portfolio_input, cfg, target_vol=target, cost_mode="stress_adjusted"
        )
        rows.append(evaluate_strategy_set(strategies, cfg, "stress_adjusted", target))
    return pd.concat(rows, ignore_index=True)


def run_market_impact_sensitivity(portfolio_input: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for coefficient in cfg.market_impact_coefficients:
        strategies, _ = build_strategy_set(
            portfolio_input, cfg, cost_mode="stress_adjusted",
            market_impact_coefficient=coefficient,
        )
        table = evaluate_strategy_set(strategies, cfg, "market_impact")
        table["Market_Impact_Coefficient"] = coefficient
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def run_breakeven_cost(portfolio_input: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    costs = np.arange(
        0.0,
        cfg.breakeven_cost_bps_max + cfg.breakeven_cost_bps_step,
        cfg.breakeven_cost_bps_step,
    )
    rows = []
    for cost in costs:
        strategies, _ = build_strategy_set(
            portfolio_input, cfg, cost_mode="constant", constant_cost_bps=float(cost)
        )
        table = evaluate_strategy_set(strategies, cfg, "constant_cost")
        table["Cost_Bps"] = cost
        rows.append(table)
    grid = pd.concat(rows, ignore_index=True)
    benchmark = grid[grid["Strategy"] == "BuyHold_Gold"][["Cost_Bps", "Sharpe"]].rename(
        columns={"Sharpe": "BuyHold_Sharpe"}
    )
    summary_rows = []
    for name in ["VT_22D_RealisedVol", "VT_EWMA_0.94", "VT_HAR", "VT_HAR_Macro", "VT_DMA"]:
        s = grid[grid["Strategy"] == name][["Cost_Bps", "Sharpe"]].merge(benchmark, on="Cost_Bps")
        if s.empty:
            continue
        s["Difference"] = s["Sharpe"] - s["BuyHold_Sharpe"]
        if s["Difference"].iloc[0] <= 0:
            breakeven = 0.0
            note = "No positive Sharpe buffer at zero cost"
        else:
            crossing = np.where(s["Difference"].to_numpy() <= 0)[0]
            if not len(crossing):
                breakeven = np.nan
                note = "No crossing inside cost grid"
            else:
                j = int(crossing[0])
                x0, x1 = s["Cost_Bps"].iloc[j - 1], s["Cost_Bps"].iloc[j]
                y0, y1 = s["Difference"].iloc[j - 1], s["Difference"].iloc[j]
                breakeven = x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x1
                note = "Linear interpolation"
        summary_rows.append({"Strategy": name, "Breakeven_Cost_Bps": breakeven, "Note": note})
    return grid, pd.DataFrame(summary_rows)


def run_delayed_signal_robustness(portfolio_input: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    strategies, _ = build_strategy_set(
        portfolio_input, cfg, cost_mode="stress_adjusted", signal_delay=1
    )
    table = evaluate_strategy_set(strategies, cfg, "one_period_signal_delay")
    table["Interpretation"] = (
        "Conservative execution robustness; the forecast is intentionally stale by one holding period."
    )
    return table


def slice_period_with_coverage(
    frame: pd.DataFrame, requested_start: Optional[str], requested_end: Optional[str]
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    start = pd.Timestamp(requested_start) if requested_start else frame.index.min()
    end = pd.Timestamp(requested_end) if requested_end else frame.index.max()
    sliced = frame.loc[(frame.index >= start) & (frame.index <= end)].copy()
    actual_start = sliced.index.min() if len(sliced) else pd.NaT
    actual_end = sliced.index.max() if len(sliced) else pd.NaT
    requested_days = max((end - start).days + 1, 1)
    actual_days = max((actual_end - actual_start).days + 1, 0) if len(sliced) else 0
    coverage = min(actual_days / requested_days, 1.0)
    return sliced, {
        "Requested_Start": start,
        "Requested_End": end,
        "Actual_Start": actual_start,
        "Actual_End": actual_end,
        "Calendar_Coverage_Ratio": coverage,
        "Is_Partial_Coverage": bool(len(sliced) and actual_start > start),
    }


def run_subsample_analysis(
    forecasts: Mapping[str, pd.DataFrame],
    strategies: Mapping[str, pd.DataFrame],
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    periods = [
        ("Full_OOS", None, None),
        ("GFC_Requested_2008_09_to_2009_06", "2008-09-01", "2009-06-30"),
        ("COVID_2020", "2020-02-15", "2020-05-31"),
        ("Post_COVID", "2020-06-01", None),
    ]
    forecast_rows = []
    strategy_rows = []
    coverage_rows = []
    reference = next(iter(forecasts.values()))
    for period, start, end in periods:
        _, coverage = slice_period_with_coverage(reference, start, end)
        coverage_rows.append({"Period": period, **coverage})
        for name, result in forecasts.items():
            sliced, _ = slice_period_with_coverage(result, start, end)
            if len(sliced):
                forecast_rows.append({"Period": period, "Model": name, **coverage,
                                      **compute_forecast_metrics(sliced)})
        for name, portfolio in strategies.items():
            sliced, _ = slice_period_with_coverage(portfolio, start, end)
            if len(sliced):
                strategy_rows.append({
                    "Period": period, "Strategy": name, **coverage,
                    **compute_portfolio_performance(sliced, cfg),
                })
    return pd.DataFrame(forecast_rows), pd.DataFrame(strategy_rows), pd.DataFrame(coverage_rows)


def circular_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    blocks = int(math.ceil(n / block_length))
    starts = rng.integers(0, n, size=blocks)
    indices: List[int] = []
    for start in starts:
        indices.extend(((start + np.arange(block_length)) % n).tolist())
    return np.asarray(indices[:n], dtype=int)


def annualised_sharpe(returns: np.ndarray, rf: np.ndarray) -> float:
    excess = returns - rf
    vol = np.std(returns, ddof=1) * np.sqrt(TRADING_DAYS)
    return float(np.mean(excess) * TRADING_DAYS / vol) if vol > 0 else np.nan


def run_portfolio_pairwise_bootstrap(
    strategies: Mapping[str, pd.DataFrame], cfg: Config
) -> pd.DataFrame:
    comparisons = [
        ("VT_22D_RealisedVol", "VT_HAR"),
        ("VT_22D_RealisedVol", "VT_DMA"),
        ("VT_HAR", "VT_DMA"),
        ("VT_EWMA_0.94", "VT_HAR"),
    ]
    rng = np.random.default_rng(cfg.random_seed)
    rows = []
    for name_a, name_b in comparisons:
        if name_a not in strategies or name_b not in strategies:
            continue
        a = strategies[name_a]
        b = strategies[name_b]
        idx = a.index.intersection(b.index)
        frame = pd.DataFrame({
            "A": a.loc[idx, "Net_Return"],
            "B": b.loc[idx, "Net_Return"],
            "RF": a.loc[idx, "Cash_Return"],
        }).dropna()
        array = frame.to_numpy(float)
        observed_sharpe = annualised_sharpe(array[:, 0], array[:, 2]) - annualised_sharpe(array[:, 1], array[:, 2])
        observed_ce3 = crra_certainty_equivalent(frame["A"], 3.0) - crra_certainty_equivalent(frame["B"], 3.0)
        observed_ce5 = crra_certainty_equivalent(frame["A"], 5.0) - crra_certainty_equivalent(frame["B"], 5.0)
        boot_sharpe = []
        boot_ce3 = []
        boot_ce5 = []
        for _ in range(cfg.bootstrap_replications):
            ids = circular_block_indices(len(frame), cfg.bootstrap_block_length, rng)
            sample = array[ids]
            boot_sharpe.append(
                annualised_sharpe(sample[:, 0], sample[:, 2])
                - annualised_sharpe(sample[:, 1], sample[:, 2])
            )
            boot_a = pd.Series(sample[:, 0])
            boot_b = pd.Series(sample[:, 1])
            boot_ce3.append(crra_certainty_equivalent(boot_a, 3.0) - crra_certainty_equivalent(boot_b, 3.0))
            boot_ce5.append(crra_certainty_equivalent(boot_a, 5.0) - crra_certainty_equivalent(boot_b, 5.0))
        boot_sharpe_arr = np.asarray(boot_sharpe)
        rows.append({
            "Strategy_A": name_a,
            "Strategy_B": name_b,
            "Observed_Sharpe_Difference_A_minus_B": observed_sharpe,
            "Sharpe_Difference_CI_2.5pct": np.nanquantile(boot_sharpe_arr, 0.025),
            "Sharpe_Difference_CI_97.5pct": np.nanquantile(boot_sharpe_arr, 0.975),
            "Bootstrap_Probability_A_Not_Better": np.mean(boot_sharpe_arr <= 0.0),
            "Observed_CE3_Difference": observed_ce3,
            "CE3_CI_2.5pct": np.nanquantile(boot_ce3, 0.025),
            "CE3_CI_97.5pct": np.nanquantile(boot_ce3, 0.975),
            "Observed_CE5_Difference": observed_ce5,
            "CE5_CI_2.5pct": np.nanquantile(boot_ce5, 0.025),
            "CE5_CI_97.5pct": np.nanquantile(boot_ce5, 0.975),
            "Block_Length": cfg.bootstrap_block_length,
            "Replications": cfg.bootstrap_replications,
            "N_Days": len(frame),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 9. Optional model robustness
# =============================================================================


def run_gpr_model(
    model: pd.DataFrame, har_macro_vars: Sequence[str], cfg: Config
) -> Optional[pd.DataFrame]:
    if not cfg.run_gpr or "z_GPR_signal" not in model.columns:
        return None
    valid = model.dropna(subset=["z_GPR_signal"]).copy()
    variables = list(har_macro_vars) + ["z_GPR_signal"]
    return run_rolling_ols(valid, variables, cfg)


def run_window_sensitivity(
    model: pd.DataFrame,
    har_vars: Sequence[str],
    har_macro_vars: Sequence[str],
    model_vars: Sequence[Sequence[str]],
    model_names: Sequence[str],
    cfg: Config,
) -> pd.DataFrame:
    rows = []
    for window in (504, 756, 1260):
        if len(model) <= window + 100:
            continue
        local = {
            "Historical_Mean": run_rolling_historical_mean(model, replace(cfg, rolling_estimation_window=window)),
            "EWMA_0.94": run_ewma(model, replace(cfg, rolling_estimation_window=window), 0.94),
            "HAR": run_rolling_ols(model, har_vars, cfg, rolling_window=window),
            "HAR_Macro": run_rolling_ols(model, har_macro_vars, cfg, rolling_window=window),
            "DMA": run_rolling_dma(model, model_vars, model_names, cfg, rolling_window=window),
        }
        for name, result in local.items():
            rows.append({"Rolling_Window": window, "Model": name, **compute_forecast_metrics(result)})
    return pd.DataFrame(rows)


def run_dma_parameter_sensitivity(
    model: pd.DataFrame,
    model_vars: Sequence[Sequence[str]],
    model_names: Sequence[str],
    cfg: Config,
) -> pd.DataFrame:
    settings = [
        ("Fast", 0.97, 0.97, 0.94),
        ("Baseline", 0.99, 0.99, 0.97),
        ("Slow", 0.995, 0.995, 0.99),
    ]
    rows = []
    for label, alpha, lambda_, kappa in settings:
        local_cfg = replace(cfg, dma_alpha=alpha, dma_lambda=lambda_, dma_kappa=kappa)
        result = run_rolling_dma(model, model_vars, model_names, local_cfg)
        rows.append({"Setting": label, "Alpha": alpha, "Lambda": lambda_, "Kappa": kappa,
                     **compute_forecast_metrics(result)})
    return pd.DataFrame(rows)


# =============================================================================
# 10. Figures
# =============================================================================


def set_figure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.20,
        "figure.dpi": 150,
        "savefig.dpi": 350,
        "pdf.fonttype": 42,
    })


def save_figure(fig: plt.Figure, cfg: Config, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.figure_dir / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(cfg.figure_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def format_date_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def make_key_figures(
    data: pd.DataFrame,
    comparison: pd.DataFrame,
    dma: pd.DataFrame,
    portfolios: Mapping[str, pd.DataFrame],
    breakeven_grid: pd.DataFrame,
    cfg: Config,
) -> None:
    if not cfg.save_figures:
        return
    set_figure_style()

    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    cc = np.sqrt(TRADING_DAYS * data["RV_close_to_close"].rolling(22).mean())
    main = np.sqrt(TRADING_DAYS * data["RV"].rolling(22).mean())
    ax.plot(data.index, cc, label="Close-to-close realised volatility")
    ax.plot(data.index, main, label=f"Main proxy: {cfg.vol_proxy}")
    ax.set_title("Risk-Proxy Alignment", loc="left", fontweight="bold")
    ax.set_ylabel("Annualised volatility")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    format_date_axis(ax)
    ax.legend(frameon=False)
    save_figure(fig, cfg, "figure_01_risk_proxy_alignment")

    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    actual = np.sqrt(TRADING_DAYS * comparison["actual_RV"].rolling(22).mean())
    ax.plot(comparison.index, actual, label="Realised, 22-day", linewidth=1.4)
    for name in ("EWMA_0.94", "HAR", "HAR_Macro", "DMA"):
        col = f"{name}_vol_ann"
        if col in comparison:
            ax.plot(comparison.index, comparison[col].rolling(10).mean(), label=name.replace("_", "+"))
    ax.set_title("Out-of-Sample Volatility Forecasts", loc="left", fontweight="bold")
    ax.set_ylabel("Annualised volatility")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    format_date_axis(ax)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, cfg, "figure_02_forecasted_volatility")

    predictive_cols = [col for col in dma if col.startswith("prob_contains_predictive_")]
    if predictive_cols:
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        for col in predictive_cols:
            ax.plot(dma.index, dma[col].rolling(5).mean(), label=col.replace("prob_contains_predictive_", ""))
        ax.set_title("DMA Forecast-Origin Inclusion Probabilities", loc="left", fontweight="bold")
        ax.set_ylabel("Predictive inclusion probability")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0.0, 1.02)
        format_date_axis(ax)
        ax.legend(frameon=False, ncol=3)
        save_figure(fig, cfg, "figure_03_dma_predictive_inclusion")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for name in ("BuyHold_Gold", "VT_22D_RealisedVol", "VT_EWMA_0.94", "VT_HAR", "VT_HAR_Macro", "VT_DMA"):
        if name in portfolios:
            wealth = (1.0 + portfolios[name]["Net_Return"]).cumprod()
            ax.plot(wealth.index, wealth, label=name.replace("_", " "))
    ax.set_title("Cost-Adjusted Cumulative Wealth", loc="left", fontweight="bold")
    ax.set_ylabel("Cumulative wealth")
    format_date_axis(ax)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, cfg, "figure_04_cumulative_wealth")

    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for name in ("BuyHold_Gold", "VT_22D_RealisedVol", "VT_HAR", "VT_HAR_Macro", "VT_DMA"):
        if name in portfolios:
            wealth = (1.0 + portfolios[name]["Net_Return"]).cumprod()
            dd = wealth / wealth.cummax() - 1.0
            ax.plot(dd.index, dd, label=name.replace("_", " "))
    ax.set_title("Cost-Adjusted Drawdowns", loc="left", fontweight="bold")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    format_date_axis(ax)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, cfg, "figure_05_drawdowns")

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for name in ("VT_22D_RealisedVol", "VT_EWMA_0.94", "VT_HAR", "VT_HAR_Macro", "VT_DMA"):
        if name in portfolios:
            ax.plot(portfolios[name].index, portfolios[name]["Executed_Weight"].rolling(22).mean(),
                    label=name.replace("_", " "))
    ax.set_title("Implemented Gold Weights, 22-Day Mean", loc="left", fontweight="bold")
    ax.set_ylabel("Gold weight")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(-0.02, 1.02)
    format_date_axis(ax)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, cfg, "figure_06_implemented_weights")

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for name in ("BuyHold_Gold", "VT_22D_RealisedVol", "VT_EWMA_0.94", "VT_HAR", "VT_HAR_Macro", "VT_DMA"):
        s = breakeven_grid[breakeven_grid["Strategy"] == name].sort_values("Cost_Bps")
        if len(s):
            ax.plot(s["Cost_Bps"], s["Sharpe"], label=name.replace("_", " "))
    ax.set_title("Transaction-Cost Breakeven", loc="left", fontweight="bold")
    ax.set_xlabel("One-way transaction cost, basis points")
    ax.set_ylabel("Sharpe ratio")
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, cfg, "figure_07_transaction_cost_breakeven")


# =============================================================================
# 11. Pipeline
# =============================================================================


def add_dma_inclusion_probabilities(
    dma: pd.DataFrame,
    model_names: Sequence[str],
    model_labels: Sequence[Sequence[str]],
    macro_candidates: Sequence[Tuple[str, str]],
) -> pd.DataFrame:
    out = dma.copy()
    for label, _ in macro_candidates:
        predictive_cols = [
            f"prob_predictive_{name}"
            for name, labels in zip(model_names, model_labels)
            if label in labels
        ]
        posterior_cols = [
            f"prob_posterior_updated_{name}"
            for name, labels in zip(model_names, model_labels)
            if label in labels
        ]
        out[f"prob_contains_predictive_{label}"] = out[predictive_cols].sum(axis=1)
        out[f"prob_contains_posterior_updated_{label}"] = out[posterior_cols].sum(axis=1)
    return out


def run_single_pipeline(cfg: Config) -> Dict[str, object]:
    ensure_output_dirs(cfg)
    log_message(cfg, "=" * 78)
    log_message(cfg, "CORRECTED GOLD VOLATILITY THESIS PIPELINE")
    log_message(cfg, "=" * 78)
    log_message(cfg, f"Gold source: {cfg.gold_spec['label']}")
    log_message(cfg, f"Volatility proxy: {cfg.vol_proxy}")

    raw = download_and_merge_raw_data(cfg)
    data = construct_realised_variance(raw, cfg)
    save_csv(data, cfg.analysis_dir / "gold_macro_dataset_corrected.csv")
    risk_alignment = make_risk_proxy_alignment_table(data, cfg)

    model, macro_candidates = construct_model_data(data, cfg)
    har_vars, har_macro_vars, dma_vars, dma_names, dma_labels = define_model_space(macro_candidates, cfg)

    forecasts_main: Dict[str, pd.DataFrame] = {
        "Historical_Mean": run_rolling_historical_mean(model, cfg),
        "Random_Walk": run_random_walk(model, cfg),
        "EWMA_0.94": run_ewma(model, cfg, 0.94),
        "EWMA_0.97": run_ewma(model, cfg, 0.97),
        "EWMA_0.99": run_ewma(model, cfg, 0.99),
        "HAR": run_rolling_ols(model, har_vars, cfg),
        "HAR_Macro": run_rolling_ols(model, har_macro_vars, cfg),
    }
    dma = run_rolling_dma(model, dma_vars, dma_names, cfg)
    dma = add_dma_inclusion_probabilities(dma, dma_names, dma_labels, macro_candidates)
    forecasts_main["DMA"] = dma

    gpr_result = run_gpr_model(model, har_macro_vars, cfg)
    forecasts_all = dict(forecasts_main)
    if gpr_result is not None:
        forecasts_all["HAR_Macro_GPR"] = gpr_result

    for name, result in forecasts_all.items():
        save_csv(result, cfg.model_dir / f"daily_forecasts_{name}.csv")
    save_csv(dma, cfg.model_dir / "daily_dma_forecasts_and_probabilities.csv")

    metrics = pd.DataFrame({name: compute_forecast_metrics(result) for name, result in forecasts_all.items()}).T
    save_csv(metrics, cfg.model_dir / "forecast_metrics_with_benchmarks.csv")

    tests = [
        clark_west_test(forecasts_main["HAR"], forecasts_main["HAR_Macro"], "HAR vs HAR_Macro"),
        dm_qlike_test(forecasts_main["HAR"], forecasts_main["DMA"], "HAR", "DMA"),
        dm_qlike_test(forecasts_main["HAR_Macro"], forecasts_main["DMA"], "HAR_Macro", "DMA"),
    ]
    for benchmark in ("Historical_Mean", "Random_Walk", "EWMA_0.94", "EWMA_0.97", "EWMA_0.99"):
        tests.append(dm_qlike_test(forecasts_main[benchmark], forecasts_main["HAR"], benchmark, "HAR"))
    if "HAR_Macro_GPR" in forecasts_all:
        tests.append(clark_west_test(
            forecasts_main["HAR_Macro"], forecasts_all["HAR_Macro_GPR"],
            "HAR_Macro vs HAR_Macro_GPR",
        ))
    tests_table = pd.DataFrame(tests)
    save_csv(tests_table, cfg.model_dir / "forecast_comparison_tests.csv", index=False)

    comparison = build_forecast_comparison(forecasts_main)
    comparison = apply_past_only_smearing(comparison, cfg)
    save_csv(comparison, cfg.model_dir / "daily_forecast_comparison_with_smearing.csv")
    smear_table = smearing_calibration_table(comparison, cfg)
    save_csv(smear_table, cfg.model_dir / "smearing_forecast_calibration.csv", index=False)

    if gpr_result is not None:
        gpr_forecasts = {
            "HAR": forecasts_main["HAR"],
            "HAR_Macro": forecasts_main["HAR_Macro"],
            "HAR_Macro_GPR": gpr_result,
        }
        gpr_comparison = build_forecast_comparison(gpr_forecasts)
        gpr_comparison = apply_past_only_smearing(
            gpr_comparison, cfg, models=("HAR", "HAR_Macro", "HAR_Macro_GPR")
        )
        save_csv(gpr_comparison, cfg.model_dir / "gpr_daily_forecast_comparison.csv")
        gpr_cfg = replace(cfg, smearing_models=("HAR", "HAR_Macro", "HAR_Macro_GPR"))
        save_csv(
            smearing_calibration_table(gpr_comparison, gpr_cfg),
            cfg.model_dir / "gpr_smearing_calibration.csv", index=False,
        )
        gpr_portfolio_input = build_portfolio_input(model, gpr_comparison, cfg)
        gpr_strategies, _ = build_strategy_set(
            gpr_portfolio_input, cfg, cost_mode="stress_adjusted"
        )
        save_csv(
            evaluate_strategy_set(gpr_strategies, cfg, "gpr_common_sample"),
            cfg.model_dir / "gpr_portfolio_performance_common_sample.csv", index=False,
        )

    portfolio_input = build_portfolio_input(model, comparison, cfg)
    save_csv(portfolio_input, cfg.model_dir / "portfolio_input_corrected.csv")
    performance, strategy_sets, weight_diagnostics = run_baseline_portfolios(portfolio_input, cfg)
    save_csv(performance, cfg.model_dir / "portfolio_performance_corrected.csv", index=False)
    save_csv(weight_diagnostics, cfg.model_dir / "weight_saturation_diagnostics_long.csv", index=False)

    daily_rows = []
    for implementation, strategies in strategy_sets.items():
        for name, portfolio in strategies.items():
            tmp = portfolio.copy()
            tmp["Implementation"] = implementation
            tmp["Strategy_Name"] = name
            daily_rows.append(tmp.reset_index())
    save_csv(pd.concat(daily_rows, ignore_index=True),
             cfg.model_dir / "strategy_daily_self_financing.csv", index=False)

    is_summary, is_daily = run_implementation_shortfall(strategy_sets, cfg)
    save_csv(is_summary, cfg.model_dir / "implementation_shortfall_corrected.csv", index=False)
    save_csv(is_daily, cfg.model_dir / "implementation_shortfall_daily_corrected.csv", index=False)

    adjustment = run_rebalancing_robustness(portfolio_input, cfg)
    save_csv(adjustment, cfg.model_dir / "portfolio_adjustment_robustness_corrected.csv", index=False)
    target_sensitivity = run_target_volatility_sensitivity(portfolio_input, cfg)
    save_csv(target_sensitivity, cfg.model_dir / "target_volatility_sensitivity_corrected.csv", index=False)
    market_impact = run_market_impact_sensitivity(portfolio_input, cfg)
    save_csv(market_impact, cfg.model_dir / "market_impact_sensitivity_corrected.csv", index=False)
    breakeven_grid, breakeven_summary = run_breakeven_cost(portfolio_input, cfg)
    save_csv(breakeven_grid, cfg.model_dir / "transaction_cost_breakeven_grid_corrected.csv", index=False)
    save_csv(breakeven_summary, cfg.model_dir / "transaction_cost_breakeven_summary_corrected.csv", index=False)

    delayed = pd.DataFrame()
    if cfg.run_delayed_execution_robustness:
        delayed = run_delayed_signal_robustness(portfolio_input, cfg)
        save_csv(delayed, cfg.model_dir / "delayed_signal_robustness.csv", index=False)

    subsample_fc, subsample_strat, coverage = run_subsample_analysis(
        forecasts_main, strategy_sets["stress_adjusted"], cfg
    )
    save_csv(subsample_fc, cfg.model_dir / "subsample_forecast_metrics_corrected.csv", index=False)
    save_csv(subsample_strat, cfg.model_dir / "subsample_strategy_performance_corrected.csv", index=False)
    save_csv(coverage, cfg.model_dir / "subsample_coverage_audit.csv", index=False)

    bootstrap = pd.DataFrame()
    if cfg.run_portfolio_bootstrap:
        bootstrap = run_portfolio_pairwise_bootstrap(strategy_sets["stress_adjusted"], cfg)
        save_csv(bootstrap, cfg.model_dir / "portfolio_pairwise_block_bootstrap.csv", index=False)

    if cfg.run_window_sensitivity:
        window_table = run_window_sensitivity(model, har_vars, har_macro_vars, dma_vars, dma_names, cfg)
        save_csv(window_table, cfg.model_dir / "rolling_window_sensitivity.csv", index=False)
    if cfg.run_dma_parameter_sensitivity:
        dma_sensitivity = run_dma_parameter_sensitivity(model, dma_vars, dma_names, cfg)
        save_csv(dma_sensitivity, cfg.model_dir / "dma_parameter_sensitivity.csv", index=False)
    if cfg.run_smearing_window_sensitivity:
        rows = []
        for window in (252, 504, 756):
            local = apply_past_only_smearing(
                build_forecast_comparison(forecasts_main), cfg, window=window
            )
            table = smearing_calibration_table(local, replace(cfg, smearing_window=window))
            table["Smearing_Window"] = window
            rows.append(table)
        save_csv(pd.concat(rows, ignore_index=True),
                 cfg.model_dir / "smearing_window_sensitivity.csv", index=False)

    make_key_figures(
        data, comparison, dma, strategy_sets["stress_adjusted"], breakeven_grid, cfg
    )

    audit = {
        "Raw_Start": raw.index.min(),
        "Raw_End": raw.index.max(),
        "Model_Start": model.index.min(),
        "Model_End": model.index.max(),
        "First_OOS_Holding_Date": next(iter(forecasts_main.values())).index.min(),
        "Last_OOS_Holding_Date": next(iter(forecasts_main.values())).index.max(),
        "N_Model_Rows": len(model),
        "N_OOS": len(next(iter(forecasts_main.values()))),
        "Gold_Source": cfg.gold_source,
        "Volatility_Proxy": cfg.vol_proxy,
        "Portfolio_Return_Definition": "close-to-close simple return",
        "Predictor_Timing": "all HAR and macro predictors lagged before holding period",
        "Turnover_Definition": "absolute target trade from return-drifted pre-trade weight",
        "DMA_Probability_Figure": "forecast-origin predictive model probabilities",
    }
    save_csv(pd.DataFrame([audit]), cfg.model_dir / "sample_and_design_audit.csv", index=False)

    readme = f"""
Corrected pipeline completed.

Recommended thesis baseline
---------------------------
Gold proxy: {cfg.gold_spec['label']}
Risk proxy: {cfg.vol_proxy}
Portfolio return: close-to-close GLD simple return
Forecast rows: holding-period dated; all predictors lagged before the holding period
Portfolio engine: self-financing with drift-corrected turnover
Main target volatility: {cfg.target_vol:.1%}

Interpretation warning
----------------------
The exact previous wording 'GLD + Parkinson baseline' should not be retained when
vol_proxy={cfg.vol_proxy}. The technically aligned wording is:
'GLD with an overnight-adjusted range-based realised-variance proxy.'
Parkinson-only results are produced only when explicitly requested and should be
reported as volatility-measurement robustness, not as the preferred allocation baseline.

Key files
---------
forecast_metrics_with_benchmarks.csv
forecast_comparison_tests.csv
daily_forecast_comparison_with_smearing.csv
smearing_forecast_calibration.csv
portfolio_performance_corrected.csv
strategy_daily_self_financing.csv
weight_saturation_diagnostics_long.csv
implementation_shortfall_corrected.csv
portfolio_adjustment_robustness_corrected.csv
target_volatility_sensitivity_corrected.csv
market_impact_sensitivity_corrected.csv
transaction_cost_breakeven_summary_corrected.csv
subsample_coverage_audit.csv
subsample_strategy_performance_corrected.csv
portfolio_pairwise_block_bootstrap.csv
risk_proxy_alignment.csv
"""
    (cfg.output_dir / "README_OUTPUTS.txt").write_text(readme, encoding="utf-8")

    return {
        "config": cfg,
        "raw": raw,
        "data": data,
        "model": model,
        "forecasts": forecasts_all,
        "metrics": metrics,
        "tests": tests_table,
        "comparison": comparison,
        "portfolio_input": portfolio_input,
        "performance": performance,
        "strategy_sets": strategy_sets,
        "risk_alignment": risk_alignment,
        "bootstrap": bootstrap,
        "coverage": coverage,
        "delayed": delayed,
    }


# =============================================================================
# 12. Self-tests
# =============================================================================


def run_self_tests() -> None:
    cfg = Config(save_figures=False, verbose=False, rolling_stress_window=2, min_stress_window=1)
    dates = pd.date_range("2020-01-01", periods=3, freq="B")
    period = pd.DataFrame({
        "asset_return": [0.10, 0.00, -0.05],
        "cash_return": [0.00, 0.00, 0.00],
        "VIX_signal": [20.0, 20.0, 20.0],
    }, index=dates)
    target = pd.Series(0.5, index=dates)
    p = simulate_self_financing_portfolio(
        period, target, cfg, "ConstantMix50", policy="full_rebalance", cost_mode="frictionless"
    )
    expected_drift = 0.5 * 1.10 / (0.5 * 1.10 + 0.5)
    assert abs(p["End_Weight"].iloc[0] - expected_drift) < 1e-12
    assert abs(p["Turnover"].iloc[1] - abs(0.5 - expected_drift)) < 1e-12

    buyhold = simulate_self_financing_portfolio(
        period, pd.Series(1.0, index=dates), cfg, "BuyHold",
        policy="initial_only", cost_mode="frictionless"
    )
    assert np.isclose(buyhold["Turnover"].iloc[0], 1.0)
    assert np.isclose(buyhold["Turnover"].iloc[1:].sum(), 0.0)

    band = simulate_self_financing_portfolio(
        period, target, cfg, "Band", policy="no_trade_band",
        policy_parameter=0.03, cost_mode="frictionless"
    )
    # The second-period gap is about 2.38%, so a 3% band should not rebalance.
    assert np.isclose(band["Turnover"].iloc[1], 0.0)

    fc = pd.DataFrame({
        "actual_log_RV": [0.0, math.log(2.0), math.log(3.0), math.log(4.0)],
        "actual_RV": [1.0, 2.0, 3.0, 4.0],
        "HAR_log_forecast": [0.0, 0.0, 0.0, 0.0],
        "HAR_RV_forecast": [1.0, 1.0, 1.0, 1.0],
    }, index=pd.date_range("2020-01-01", periods=4))
    local_cfg = replace(cfg, smearing_window=2, smearing_min_periods=1, smearing_models=("HAR",))
    smeared = apply_past_only_smearing(fc, local_cfg)
    assert np.isnan(smeared["HAR_smearing_factor"].iloc[0])
    assert np.isclose(smeared["HAR_smearing_factor"].iloc[1], 1.0)

    prior = np.array([0.7, 0.3])
    predictive = dma_predictive_probabilities(prior, 0.9)
    assert np.isclose(predictive.sum(), 1.0)
    assert not np.allclose(predictive, prior)

    print("All corrected-pipeline self-tests passed.")


# =============================================================================
# 13. CLI
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corrected gold volatility thesis pipeline")
    parser.add_argument("--start-date", default="2004-11-18")
    parser.add_argument("--end-date", default="2026-01-01", help="Exclusive end date")
    parser.add_argument("--gold-source", default="yahoo_gld", choices=("yahoo_gld", "yahoo_gcf", "yahoo_xauusd"))
    parser.add_argument("--vol-proxy", default="overnight_rs", choices=SUPPORTED_VOL_PROXIES)
    parser.add_argument("--output-root", default="gold_thesis_corrected_outputs")
    parser.add_argument("--run-gpr", action="store_true")
    parser.add_argument("--gpr-file")
    parser.add_argument("--gpr-url")
    parser.add_argument("--run-proxy-robustness", action="store_true")
    parser.add_argument("--run-window-sensitivity", action="store_true")
    parser.add_argument("--run-dma-parameter-sensitivity", action="store_true")
    parser.add_argument("--run-smearing-window-sensitivity", action="store_true")
    parser.add_argument("--skip-delayed-execution", action="store_true")
    parser.add_argument("--skip-portfolio-bootstrap", action="store_true")
    parser.add_argument("--bootstrap-replications", type=int, default=2000)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--run-all-robustness", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    all_robust = bool(args.run_all_robustness)
    return Config(
        start_date=args.start_date,
        end_date=args.end_date,
        gold_source=args.gold_source,
        vol_proxy=args.vol_proxy,
        output_root=args.output_root,
        run_gpr=args.run_gpr,
        gpr_file=args.gpr_file,
        gpr_url=args.gpr_url,
        run_proxy_robustness=args.run_proxy_robustness or all_robust,
        run_window_sensitivity=args.run_window_sensitivity or all_robust,
        run_dma_parameter_sensitivity=args.run_dma_parameter_sensitivity or all_robust,
        run_smearing_window_sensitivity=args.run_smearing_window_sensitivity or all_robust,
        run_delayed_execution_robustness=not args.skip_delayed_execution,
        run_portfolio_bootstrap=not args.skip_portfolio_bootstrap,
        bootstrap_replications=args.bootstrap_replications,
        save_figures=not args.no_figures,
        verbose=not args.quiet,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_tests()
        return 0
    cfg = config_from_args(args)
    run_single_pipeline(cfg)

    if cfg.run_proxy_robustness:
        for proxy in ("close_to_close", "overnight_parkinson", "parkinson"):
            if proxy == cfg.vol_proxy:
                continue
            robustness_cfg = replace(
                cfg,
                vol_proxy=proxy,
                run_proxy_robustness=False,
                run_window_sensitivity=False,
                run_dma_parameter_sensitivity=False,
                run_smearing_window_sensitivity=False,
            )
            run_single_pipeline(robustness_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())