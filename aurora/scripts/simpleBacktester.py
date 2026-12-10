#!/usr/bin/env python3
"""
Self-contained, deterministic Daily + 1-Minute OHLC backtester for NexusTrade
Python SDK portfolios (and NexusTrade strategy dicts/JSON).

Design goals:
- Executes real MIT-licensed NexusTrade Python SDK strategies (`nt.portfolio`,
  `nt.strategy`, `nt.buy`, `nt.sell`, `nt.dynamic_rebalance` with `nt.filter` +
  `nt.select_top` + `weight_indicator` + `deployment_percent`) cleanly offline.
- Zero lookahead: indicators & conditions evaluated at bar t close using bars[0..=t];
  fills execute at bar t+1 open (default) or bar t close with configurable bps friction.
- Exact reference Sortino/Sharpe/MaxDrawdown math (annualized on
  daily end-of-day equity returns for both Day and Minute runs; downside_dev == 0 -> -1.0
  so short-window 0-down-day strategies cannot game Sortino).
- Same-Basket Equal-Weight Buy-and-Hold benchmarking + transparent ASSET_1..K remapping.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


SUPPORTED_ACTIONS = {"Buy", "Sell", "Rebalance", "DynamicRebalance"}
SUPPORTED_COMPARISONS = {
    "greaterThan",
    "greaterThanOrEqual",
    "lessThan",
    "lessThanOrEqual",
    "equal",
    "equalTo",
    "notEqual",
    "notEqualTo",
    "crossAbove",
    "crossBelow",
}


@dataclass
class BacktestResult:
    valid: bool
    error: Optional[str]
    interval: str
    initial_value: float
    final_value: float
    percent_change: float
    benchmark_percent_change: float
    spy_percent_change: float
    alpha_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    num_trades: int
    avg_cash_fraction: float
    score: float
    start_date: str
    end_date: str
    bars: int
    trading_days: int
    bh_daily_corr: float = 0.0
    ulcer_index: float = 0.0
    ulcer_performance_index: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "error": self.error,
            "interval": self.interval,
            "initial_value": round(self.initial_value, 4),
            "final_value": round(self.final_value, 4),
            "percent_change": round(self.percent_change, 4),
            "benchmark_percent_change": round(self.benchmark_percent_change, 4),
            "spy_percent_change": round(self.spy_percent_change, 4),
            "alpha_pct": round(self.alpha_pct, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "sortino_ratio": round(self.sortino_ratio, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "ulcer_index": round(self.ulcer_index, 4),
            "ulcer_performance_index": round(self.ulcer_performance_index, 4),
            "num_trades": self.num_trades,
            "avg_cash_fraction": round(self.avg_cash_fraction, 4),
            "score": round(self.score, 6),
            "start_date": self.start_date,
            "end_date": self.end_date,
            "bars": self.bars,
            "trading_days": self.trading_days,
            "bh_daily_corr": round(self.bh_daily_corr, 4),
        }


def compute_oos_backtest_score(
    *,
    sortino_ratio: float,
    alpha_pct: float,
    max_drawdown: float,
    percent_change: float,
    benchmark_percent_change: float,
    num_trades: int,
    avg_cash_fraction: float = 0.0,
    benchmark_sortino: float = 0.0,
    score_mode: str = "uncapped_v2",
) -> float:
    """
    Audited OOS strategy score:
    - Dead / trivial-exposure strategy (0 trades, > 95% average cash in uncapped_v2/relative_sortino_v3
      or > 90% in legacy_r1, or zero return & zero drawdown): dead floor.
    - `uncapped_v2`: ZERO hard clips and ZERO drawdown cliffs (absolute Sortino + relative alpha + linear DD).
    - `relative_sortino_v3`: Same as `uncapped_v2`, except Sortino is measured RELATIVE to same-basket
      equal-weight Buy-and-Hold Sortino: `asinh((effective_sortino - benchmark_sortino) / 2.0)`.
      A pure Buy-and-Hold scores ~0 (neutral) instead of collecting the basket's absolute Sortino,
      so GRPO must genuinely improve risk-adjusted return over holding to earn positive reward.
    - `legacy_r1`: original Round-1 clipped formula kept strictly for backward-audit comparison.
    """
    cash_cutoff = 0.90 if score_mode == "legacy_r1" else 0.95
    if (
        num_trades == 0
        or avg_cash_fraction > cash_cutoff
        or (abs(percent_change) < 1e-6 and abs(max_drawdown) < 1e-6)
    ):
        return -0.50 if score_mode == "legacy_r1" else -2.00
    if not (math.isfinite(sortino_ratio) and math.isfinite(alpha_pct) and math.isfinite(max_drawdown)):
        return -1.0 if score_mode == "legacy_r1" else -2.50

    effective_sortino = sortino_ratio
    if percent_change < benchmark_percent_change and percent_change < 5.0 and effective_sortino > 0.0:
        cash_damp = max(0.0, percent_change / 5.0)
        effective_sortino *= cash_damp

    abs_dd = min(100.0, max(0.0, abs(max_drawdown)))
    if score_mode == "legacy_r1":
        sortino_term = max(-1.0, min(1.0, effective_sortino / 3.0))
        alpha_term = max(-1.0, min(1.0, alpha_pct / 40.0))
        if abs_dd <= 50.0:
            dd_term = 1.0
        else:
            dd_term = max(-1.0, 1.0 - (abs_dd - 50.0) / 25.0)
        return float(0.50 * sortino_term + 0.35 * alpha_term + 0.15 * dd_term)

    if score_mode == "relative_sortino_v3":
        b_sort = benchmark_sortino if math.isfinite(benchmark_sortino) else 0.0
        sortino_term = math.asinh((effective_sortino - b_sort) / 2.0)
    else:
        sortino_term = math.asinh(effective_sortino / 2.0)
    alpha_term = math.asinh(alpha_pct / 25.0)
    dd_term = 1.0 - 2.0 * (abs_dd / 100.0)
    return float(0.50 * sortino_term + 0.35 * alpha_term + 0.15 * dd_term)


def compute_equity_statistics(
    bar_equity: np.ndarray,
    daily_equity: Optional[np.ndarray] = None,
    risk_free_annual_pct: float = 0.0,
    periods_per_year: float = 252.0,
) -> Tuple[float, float, float, float]:
    """
    Matches reference excess_return_ratios + max_drawdown calculation.
    - max_drawdown is computed over every bar (catches intraday drawdowns on Minute runs).
    - Sharpe & Sortino are computed on daily end-of-day equity returns (252 periods/yr).
    - When downside_dev == 0, returns -1.0 (prevents
      short-window 0-down-day Sortino gaming).
    """
    if len(bar_equity) < 2 or bar_equity[0] <= 0:
        return 0.0, -1.0, -1.0, 0.0

    pct_change = ((bar_equity[-1] - bar_equity[0]) / bar_equity[0]) * 100.0

    running_max = np.maximum.accumulate(bar_equity)
    drawdowns = np.where(running_max > 0, (running_max - bar_equity) / running_max * 100.0, 0.0)
    max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0

    eq_for_ratios = daily_equity if (daily_equity is not None and len(daily_equity) >= 2) else bar_equity
    prev = eq_for_ratios[:-1]
    curr = eq_for_ratios[1:]
    valid_mask = prev > 0
    if not np.any(valid_mask):
        return float(pct_change), -1.0, -1.0, max_dd

    returns = (curr[valid_mask] - prev[valid_mask]) / prev[valid_mask]
    if len(returns) < 2:
        return float(pct_change), -1.0, -1.0, max_dd

    per_period_rf = (1.0 + risk_free_annual_pct / 100.0) ** (1.0 / periods_per_year) - 1.0
    excess = returns - per_period_rf
    ann_factor = math.sqrt(periods_per_year)
    mean_excess = float(np.mean(excess))

    downside = np.minimum(excess, 0.0)
    downside_dev = float(math.sqrt(float(np.mean(downside * downside))))
    if downside_dev > 1e-12 and math.isfinite(downside_dev):
        sortino = ann_factor * mean_excess / downside_dev
    else:
        sortino = -1.0

    std_excess = float(np.std(excess, ddof=1))
    if std_excess > 1e-12 and math.isfinite(std_excess):
        sharpe = ann_factor * mean_excess / std_excess
    else:
        sharpe = -1.0

    return float(pct_change), float(sharpe), float(sortino), max_dd


class PriceStore:
    """Aligned Daily or 1-Minute OHLCV arrays for a fixed universe of tickers."""

    def __init__(self, df: pd.DataFrame, interval: str = "Day", periods_per_year: Optional[float] = None):
        self.interval = "Minute" if interval.lower().startswith("min") else "Day"
        norm = df.copy()
        norm.columns = [c.lower() for c in norm.columns]
        if "symbol" in norm.columns and "ticker" not in norm.columns:
            norm = norm.rename(columns={"symbol": "ticker"})
        if "datetime" in norm.columns and "date" not in norm.columns:
            norm = norm.rename(columns={"datetime": "date"})

        required = {"date", "ticker", "open", "high", "low", "close"}
        missing = required - set(norm.columns)
        if missing:
            raise ValueError(f"Price DataFrame missing required columns: {sorted(missing)}")
        if "volume" not in norm.columns:
            norm["volume"] = 0.0

        norm["date"] = pd.to_datetime(norm["date"]).dt.tz_localize(None)
        if self.interval == "Day":
            norm["date"] = norm["date"].dt.normalize()
        norm["ticker"] = norm["ticker"].astype(str).str.upper().str.strip()
        norm = norm.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")

        self.dates = pd.DatetimeIndex(sorted(norm["date"].unique()))
        self.day_codes = self.dates.normalize()
        mins_of_day = (self.dates.hour * 60 + self.dates.minute).to_numpy(dtype=np.float64)
        self.minutes_after_open = np.maximum(0.0, mins_of_day - 570.0)
        self.minutes_until_close = np.maximum(0.0, 960.0 - mins_of_day)

        _, day_idx = np.unique(self.day_codes.asi8, return_inverse=True)
        self.day_ordinal = day_idx.astype(np.int64)
        self.is_day_end = np.empty(len(self.dates), dtype=bool)
        if len(self.dates) > 0:
            self.is_day_end[:-1] = self.day_ordinal[:-1] != self.day_ordinal[1:]
            self.is_day_end[-1] = True

        iso = self.day_codes.isocalendar()
        week_key = iso.year.to_numpy(dtype=np.int64) * 100 + iso.week.to_numpy(dtype=np.int64)
        self.is_new_week = np.zeros(len(self.dates), dtype=np.float64)
        if len(self.dates) > 0:
            self.is_new_week[0] = 1.0
            self.is_new_week[1:] = (week_key[1:] != week_key[:-1]).astype(np.float64)

        self.tickers = sorted(norm["ticker"].unique())
        if periods_per_year is not None:
            self.periods_per_year = float(periods_per_year)
        elif self.interval == "Day" and len(self.dates) >= 30 and float((self.dates.dayofweek >= 5).mean()) > 0.10:
            self.periods_per_year = 365.0
        else:
            self.periods_per_year = 252.0

        self.data: Dict[str, Dict[str, np.ndarray]] = {}
        self.last_active_idx: Dict[str, int] = {}
        for ticker, grp in norm.groupby("ticker"):
            aligned = grp.set_index("date").reindex(self.dates)
            raw_valid = aligned["close"].notna().to_numpy()
            self.last_active_idx[ticker] = int(np.flatnonzero(raw_valid)[-1]) if np.any(raw_valid) else -1
            for col in ("open", "high", "low", "close"):
                aligned[col] = aligned[col].ffill()
            aligned["volume"] = aligned["volume"].fillna(0.0)
            self.data[ticker] = {
                col: aligned[col].to_numpy(dtype=np.float64)
                for col in ("open", "high", "low", "close", "volume")
            }

        self._cache_lock = threading.Lock()
        self._indicator_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
        self._fundamentals_by_ticker: Dict[str, pd.DataFrame] = {}
        self._reports_by_ticker: Dict[str, pd.DataFrame] = {}
        self._index_series: Dict[str, np.ndarray] = {}

    def load_round2_sidecars(
        self,
        *,
        fundamentals_path: Optional[str] = None,
        stock_reports_path: Optional[str] = None,
        index_signals_path: Optional[str] = None,
    ) -> "PriceStore":
        """Attach optional point-in-time SEC fundamentals, StockReport ratings, and VIX/SPX index signals."""
        if fundamentals_path and Path(fundamentals_path).exists():
            fdf = pd.read_parquet(fundamentals_path)
            fdf["ticker"] = fdf["ticker"].astype(str).str.upper().str.strip()
            fdf["avail_day"] = pd.to_datetime(fdf["date"]).dt.tz_localize(None).dt.normalize()
            if "periodEnd" in fdf.columns:
                fdf["period_end_day"] = pd.to_datetime(fdf["periodEnd"]).dt.tz_localize(None).dt.normalize()
            else:
                fdf["period_end_day"] = fdf["avail_day"]
            self._fundamentals_by_ticker = {
                t: grp.sort_values(["avail_day", "period_end_day"]).reset_index(drop=True)
                for t, grp in fdf.groupby("ticker")
            }

        if stock_reports_path and Path(stock_reports_path).exists():
            rdf = pd.read_parquet(stock_reports_path)
            rdf["ticker"] = rdf["ticker"].astype(str).str.upper().str.strip()
            rdf["avail_day"] = pd.to_datetime(rdf["date"]).dt.tz_localize(None).dt.normalize()
            self._reports_by_ticker = {
                t: grp.sort_values(["avail_day"]).reset_index(drop=True)
                for t, grp in rdf.groupby("ticker")
            }

        if index_signals_path and Path(index_signals_path).exists():
            idf = pd.read_parquet(index_signals_path)
            idf["ticker"] = idf["ticker"].astype(str).str.upper().str.strip()
            idf["day"] = pd.to_datetime(idf["date"]).dt.tz_localize(None).dt.normalize()
            idf = idf.sort_values(["ticker", "day"]).drop_duplicates(["ticker", "day"], keep="last")
            for metric, grp in idf.groupby("ticker"):
                s = grp.set_index("day")["close"]
                # Align to every bar's day_code via reindex + forward-fill (zero lookahead)
                union_days = s.index.union(self.day_codes).sort_values()
                aligned = s.reindex(union_days).ffill().reindex(self.day_codes)
                self._index_series[str(metric).upper()] = aligned.to_numpy(dtype=np.float64)

        self._indicator_cache.clear()
        return self

    @classmethod
    def from_parquet(cls, path: str, interval: str = "Day") -> "PriceStore":
        return cls(pd.read_parquet(path), interval=interval)

    @classmethod
    def from_csv(cls, path: str, interval: str = "Day") -> "PriceStore":
        return cls(pd.read_csv(path), interval=interval)

    def slice_indices(self, start_date: str, end_date: str) -> Tuple[int, int]:
        sd = pd.Timestamp(start_date).normalize()
        ed = pd.Timestamp(end_date).normalize()
        mask = (self.day_codes >= sd) & (self.day_codes <= ed)
        idxs = np.nonzero(mask)[0]
        if len(idxs) < 2:
            raise ValueError(f"Insufficient bars in window {start_date}..{end_date}")
        return int(idxs[0]), int(idxs[-1])

    def get_series(self, ticker: str, field: str = "close") -> np.ndarray:
        t = ticker.upper().strip()
        if t not in self.data:
            raise KeyError(f"Unknown ticker '{ticker}'")
        return self.data[t][field]

    def sma(self, ticker: str, length: int, field: str = "close") -> np.ndarray:
        length = max(1, int(length))
        key = ("sma", ticker.upper(), length, field)
        if key not in self._indicator_cache:
            s = pd.Series(self.get_series(ticker, field))
            self._indicator_cache[key] = s.rolling(length, min_periods=length).mean().to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def ema(self, ticker: str, length: int, field: str = "close") -> np.ndarray:
        length = max(1, int(length))
        key = ("ema", ticker.upper(), length, field)
        if key not in self._indicator_cache:
            s = pd.Series(self.get_series(ticker, field))
            self._indicator_cache[key] = s.ewm(span=length, adjust=False, min_periods=length).mean().to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def roc(self, ticker: str, length: int) -> np.ndarray:
        length = max(1, int(length))
        key = ("roc", ticker.upper(), length)
        if key not in self._indicator_cache:
            c = pd.Series(self.get_series(ticker, "close"))
            self._indicator_cache[key] = (c.pct_change(periods=length) * 100.0).to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def rsi(self, ticker: str, length: int = 14) -> np.ndarray:
        length = max(2, int(length))
        key = ("rsi", ticker.upper(), length)
        if key not in self._indicator_cache:
            c = pd.Series(self.get_series(ticker, "close"))
            delta = c.diff()
            gain = delta.clip(lower=0.0)
            loss = (-delta).clip(lower=0.0)
            avg_gain = gain.ewm(span=length, min_periods=length, adjust=False).mean()
            avg_loss = loss.ewm(span=length, min_periods=length, adjust=False).mean()
            rs = avg_gain / avg_loss.replace(0.0, np.nan)
            rsi = 100.0 - (100.0 / (1.0 + rs))
            rsi = rsi.where(avg_loss > 0.0, 100.0)
            rsi = rsi.where(c.index >= length, np.nan)
            self._indicator_cache[key] = rsi.to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def price_stddev(self, ticker: str, length: int = 20) -> np.ndarray:
        length = max(2, int(length))
        key = ("pstd", ticker.upper(), length)
        if key not in self._indicator_cache:
            c = pd.Series(self.get_series(ticker, "close"))
            self._indicator_cache[key] = c.rolling(length, min_periods=length).std(ddof=0).to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def volatility(self, ticker: str, length: int = 20) -> np.ndarray:
        length = max(2, int(length))
        key = ("vol", ticker.upper(), length)
        if key not in self._indicator_cache:
            c = pd.Series(self.get_series(ticker, "close"))
            r = c.pct_change()
            ann = math.sqrt(252.0 * 390.0) if self.interval == "Minute" else math.sqrt(252.0)
            vol = r.rolling(length, min_periods=length).std(ddof=1) * ann * 100.0
            self._indicator_cache[key] = vol.to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def atr(self, ticker: str, length: int = 14) -> np.ndarray:
        length = max(1, int(length))
        key = ("atr", ticker.upper(), length)
        if key not in self._indicator_cache:
            h = pd.Series(self.get_series(ticker, "high"))
            l = pd.Series(self.get_series(ticker, "low"))
            c = pd.Series(self.get_series(ticker, "close"))
            prev_c = c.shift(1)
            tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
            self._indicator_cache[key] = tr.rolling(length, min_periods=length).mean().to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def bollinger_signed(self, ticker: str, length: int = 20, num_std: float = 2.0) -> np.ndarray:
        length = max(2, int(length))
        key = ("bb_s", ticker.upper(), length, float(num_std))
        if key not in self._indicator_cache:
            c = pd.Series(self.get_series(ticker, "close"))
            mid = c.rolling(length, min_periods=length).mean()
            sd = c.rolling(length, min_periods=length).std(ddof=0)
            self._indicator_cache[key] = (mid + num_std * sd).to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def max_price(self, ticker: str, length: int = 20) -> np.ndarray:
        length = max(1, int(length))
        key = ("maxp", ticker.upper(), length)
        if key not in self._indicator_cache:
            h = pd.Series(self.get_series(ticker, "high"))
            self._indicator_cache[key] = h.rolling(length, min_periods=length).max().to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def min_price(self, ticker: str, length: int = 20) -> np.ndarray:
        length = max(1, int(length))
        key = ("minp", ticker.upper(), length)
        if key not in self._indicator_cache:
            l = pd.Series(self.get_series(ticker, "low"))
            self._indicator_cache[key] = l.rolling(length, min_periods=length).min().to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def vwap(self, ticker: str) -> np.ndarray:
        key = ("vwap", ticker.upper())
        if key not in self._indicator_cache:
            h = self.get_series(ticker, "high")
            l = self.get_series(ticker, "low")
            c = self.get_series(ticker, "close")
            v = self.get_series(ticker, "volume")
            tp = (h + l + c) / 3.0
            df_tmp = pd.DataFrame({"day": self.day_ordinal, "pv": tp * v, "v": v})
            cum_pv = df_tmp.groupby("day")["pv"].cumsum().to_numpy(dtype=np.float64)
            cum_v = df_tmp.groupby("day")["v"].cumsum().to_numpy(dtype=np.float64)
            out = np.divide(cum_pv, cum_v, out=tp.copy(), where=cum_v > 0.0)
            self._indicator_cache[key] = out
        return self._indicator_cache[key]

    def rolling_max_drawdown(self, ticker: str, length: int = 252) -> np.ndarray:
        """
        Matches NexusTrade SDK MaxDrawdown (portfolio.py:2471):
        Largest peak-to-trough percentage decline inside the trailing window,
        reported as a POSITIVE number in [0, 100] (never negative).
        """
        length = max(2, int(length))
        key = ("mdd", ticker.upper(), length)
        if key not in self._indicator_cache:
            c = self.get_series(ticker, "close")
            n = len(c)
            out = np.zeros(n, dtype=np.float64)
            for i in range(n):
                start = max(0, i - length + 1)
                w = c[start : i + 1]
                valid = w[np.isfinite(w) & (w > 0.0)]
                if len(valid) < 2:
                    out[i] = 0.0
                    continue
                rmax = np.maximum.accumulate(valid)
                dds = ((rmax - valid) / rmax) * 100.0
                out[i] = float(max(0.0, np.max(dds)))
            with self._cache_lock:
                self._indicator_cache[key] = out
        return self._indicator_cache[key]

    def macd(
        self,
        ticker: str,
        fast_length: int = 12,
        slow_length: int = 26,
        signal_length: int = 9,
        line: str = "macd",
    ) -> np.ndarray:
        fast_length = max(1, int(fast_length))
        slow_length = max(fast_length + 1, int(slow_length))
        signal_length = max(1, int(signal_length))
        line_norm = str(line or "macd").lower().strip()
        key = ("macd", ticker.upper(), fast_length, slow_length, signal_length, line_norm)
        if key not in self._indicator_cache:
            fast = pd.Series(self.ema(ticker, fast_length, "close"))
            slow = pd.Series(self.ema(ticker, slow_length, "close"))
            macd_line = fast - slow
            signal_line = macd_line.ewm(span=signal_length, adjust=False, min_periods=signal_length).mean()
            if line_norm == "signal":
                out = signal_line
            elif line_norm == "histogram":
                out = macd_line - signal_line
            else:
                out = macd_line
            self._indicator_cache[key] = out.to_numpy(dtype=np.float64)
        return self._indicator_cache[key]

    def index_level(self, metric: str) -> np.ndarray:
        m = str(metric or "VIX").upper().strip()
        if m not in self._index_series:
            raise ValueError(f"Index '{m}' not loaded in PriceStore (loaded: {sorted(self._index_series.keys())})")
        return self._index_series[m]

    def stock_report(self, ticker: str, cadence: str = "Annual") -> np.ndarray:
        t_sym = ticker.upper().strip()
        cad = "Quarterly" if str(cadence or "Annual").lower().startswith("q") else "Annual"
        key = ("stock_report", t_sym, cad)
        if key in self._indicator_cache:
            return self._indicator_cache[key]
        out = np.full(len(self.dates), np.nan, dtype=np.float64)
        df = self._reports_by_ticker.get(t_sym)
        if df is None or df.empty:
            self._indicator_cache[key] = out
            return out

        sub = df if cad == "Quarterly" else df[df["table_cadence"] == "Annual"]
        if sub.empty:
            self._indicator_cache[key] = out
            return out

        # Tie-break priority: FY (3) > Q1..Q4 (2) > IPO (1)
        def _prio(fp: Any) -> int:
            s = str(fp or "").upper()
            if s == "FY":
                return 3
            if s == "IPO":
                return 1
            return 2

        rows = []
        for _, r in sub.iterrows():
            rating = r.get("rating")
            if rating is None or not math.isfinite(float(rating)):
                continue
            rows.append((
                pd.Timestamp(r["avail_day"]),
                _prio(r.get("fiscalPeriod")),
                int(r["fiscalYear"]) if pd.notna(r.get("fiscalYear")) else 0,
                str(r.get("fiscalPeriod") or "").upper(),
                float(rating),
            ))
        rows.sort(key=lambda x: (x[0], x[1]))

        day_arr = self.day_codes
        best_val = np.nan
        best_fy = -1
        best_is_fy = False
        r_idx = 0
        n_rows = len(rows)
        for i in range(len(day_arr)):
            cur_day = day_arr[i]
            while r_idx < n_rows and rows[r_idx][0] <= cur_day:
                _ad, _pr, fy, fp, val = rows[r_idx]
                # An IPO rating is superseded once an FY rating of its year or later exists
                if fp == "IPO" and best_is_fy and best_fy >= fy:
                    pass
                else:
                    best_val = val
                    if fp == "FY":
                        best_is_fy = True
                        best_fy = max(best_fy, fy)
                r_idx += 1
            out[i] = best_val

        self._indicator_cache[key] = out
        return out

    def _pit_fundamental_raw(self, ticker: str, metric: str, ttm: bool = False) -> np.ndarray:
        t_sym = ticker.upper().strip()
        key = ("fund_raw", t_sym, metric, bool(ttm))
        if key in self._indicator_cache:
            return self._indicator_cache[key]
        out = np.full(len(self.dates), np.nan, dtype=np.float64)
        df = self._fundamentals_by_ticker.get(t_sym)
        if df is None or df.empty or metric not in df.columns:
            self._indicator_cache[key] = out
            return out

        # Pre-extract point-in-time events sorted by avail_day
        q_events = []
        a_events = []
        for _, r in df.iterrows():
            v = r.get(metric)
            if v is None or not math.isfinite(float(v)):
                continue
            item = (
                pd.Timestamp(r["avail_day"]),
                pd.Timestamp(r["period_end_day"]),
                str(r.get("accession") or ""),
                float(v),
            )
            if str(r.get("period_type") or "") == "Annual":
                a_events.append(item)
            else:
                q_events.append(item)
        q_events.sort(key=lambda x: (x[0], x[2]))
        a_events.sort(key=lambda x: (x[0], x[2]))

        day_arr = self.day_codes
        q_by_pe: Dict[pd.Timestamp, float] = {}
        a_by_pe: Dict[pd.Timestamp, float] = {}
        qi, ai = 0, 0
        nq, na = len(q_events), len(a_events)
        cur_val = np.nan

        for i in range(len(day_arr)):
            cur_day = day_arr[i]
            changed = False
            while qi < nq and q_events[qi][0] <= cur_day:
                _, pe, _, val = q_events[qi]
                q_by_pe[pe] = val
                qi += 1
                changed = True
            while ai < na and a_events[ai][0] <= cur_day:
                _, pe, _, val = a_events[ai]
                a_by_pe[pe] = val
                ai += 1
                changed = True
            if changed:
                if ttm:
                    if len(q_by_pe) >= 4:
                        top4 = sorted(q_by_pe.keys(), reverse=True)[:4]
                        cur_val = float(sum(q_by_pe[k] for k in top4))
                    elif a_by_pe:
                        cur_val = float(a_by_pe[max(a_by_pe.keys())])
                    else:
                        cur_val = np.nan
                else:
                    if q_by_pe:
                        cur_val = float(q_by_pe[max(q_by_pe.keys())])
                    elif a_by_pe:
                        cur_val = float(a_by_pe[max(a_by_pe.keys())])
                    else:
                        cur_val = np.nan
            out[i] = cur_val

        self._indicator_cache[key] = out
        return out

    def fundamental(self, ticker: str, metric: str) -> np.ndarray:
        t_sym = ticker.upper().strip()
        m = str(metric).strip()
        if m == "closingPrice":
            return self.get_series(t_sym, "close")
        if m == "openingPrice":
            return self.get_series(t_sym, "open")
        if m == "highestPrice":
            return self.get_series(t_sym, "high")
        if m == "lowestPrice":
            return self.get_series(t_sym, "low")
        if m == "volume":
            return self.get_series(t_sym, "volume")

        key = ("fund", t_sym, m)
        if key in self._indicator_cache:
            return self._indicator_cache[key]

        if m == "marketCap":
            close = self.get_series(t_sym, "close")
            shares = self._pit_fundamental_raw(t_sym, "commonStockSharesOutstanding", ttm=False)
            out = np.where((shares > 0) & np.isfinite(close), close * shares, np.nan)
        elif m == "peRatioTTM":
            mc = self.fundamental(t_sym, "marketCap")
            ni = self._pit_fundamental_raw(t_sym, "netIncome", ttm=True)
            out = np.where((ni > 0) & np.isfinite(mc), mc / ni, np.nan)
        elif m == "psRatioTTM":
            mc = self.fundamental(t_sym, "marketCap")
            rev = self._pit_fundamental_raw(t_sym, "totalRevenue", ttm=True)
            out = np.where((rev > 0) & np.isfinite(mc), mc / rev, np.nan)
        elif m == "pbRatioTTM":
            mc = self.fundamental(t_sym, "marketCap")
            assets = self._pit_fundamental_raw(t_sym, "totalAssets", ttm=False)
            liab = self._pit_fundamental_raw(t_sym, "totalLiab", ttm=False)
            bv = assets - liab
            out = np.where((bv > 0) & np.isfinite(mc), mc / bv, np.nan)
        elif m == "enterpriseValue":
            mc = self.fundamental(t_sym, "marketCap")
            st_d = np.nan_to_num(self._pit_fundamental_raw(t_sym, "shortTermDebt", ttm=False), nan=0.0)
            lt_d = np.nan_to_num(self._pit_fundamental_raw(t_sym, "longTermDebt", ttm=False), nan=0.0)
            cash = np.nan_to_num(self._pit_fundamental_raw(t_sym, "cash", ttm=False), nan=0.0)
            out = np.where(np.isfinite(mc), mc + st_d + lt_d - cash, np.nan)
        elif m == "epsActual":
            ni = self._pit_fundamental_raw(t_sym, "netIncome", ttm=False)
            sh = self._pit_fundamental_raw(t_sym, "commonStockSharesOutstanding", ttm=False)
            out = np.where((sh > 0) & np.isfinite(ni), ni / sh, np.nan)
        else:
            flow_metrics = {"totalRevenue", "grossProfit", "operatingIncome", "ebitda", "netIncome", "freeCashFlow"}
            out = self._pit_fundamental_raw(t_sym, m, ttm=(m in flow_metrics))

        self._indicator_cache[key] = out.astype(np.float64, copy=False)
        return self._indicator_cache[key]

    def cagr(self, ticker: str, metric: str, years: int = 3) -> np.ndarray:
        t_sym = ticker.upper().strip()
        yrs = max(1, int(round(float(years))))
        m = str(metric).strip()
        key = ("cagr", t_sym, m, yrs)
        if key in self._indicator_cache:
            return self._indicator_cache[key]
        out = np.full(len(self.dates), np.nan, dtype=np.float64)
        df = self._fundamentals_by_ticker.get(t_sym)
        if df is None or df.empty or m not in df.columns:
            self._indicator_cache[key] = out
            return out

        ann = df[df["period_type"] == "Annual"]
        events = []
        for _, r in ann.iterrows():
            v = r.get(m)
            if v is None or not math.isfinite(float(v)):
                continue
            events.append((pd.Timestamp(r["avail_day"]), pd.Timestamp(r["period_end_day"]), str(r.get("accession") or ""), float(v)))
        events.sort(key=lambda x: (x[0], x[2]))

        day_arr = self.day_codes
        by_pe: Dict[pd.Timestamp, float] = {}
        ei = 0
        ne = len(events)
        cur_val = np.nan
        for i in range(len(day_arr)):
            cur_day = day_arr[i]
            changed = False
            while ei < ne and events[ei][0] <= cur_day:
                _, pe, _, val = events[ei]
                by_pe[pe] = val
                ei += 1
                changed = True
            if changed:
                if len(by_pe) >= yrs + 1:
                    pes = sorted(by_pe.keys(), reverse=True)
                    end_v = by_pe[pes[0]]
                    start_v = by_pe[pes[yrs]]
                    if end_v > 0.0 and start_v > 0.0:
                        cur_val = float((math.pow(end_v / start_v, 1.0 / yrs) - 1.0) * 100.0)
                    else:
                        cur_val = np.nan
                else:
                    cur_val = np.nan
            out[i] = cur_val

        self._indicator_cache[key] = out
        return out


def _resolve_symbol(raw: Optional[str], ticker_map: Optional[Dict[str, str]]) -> Optional[str]:
    if raw is None:
        return None
    sym = str(raw).upper().strip()
    if not sym:
        return None
    if ticker_map is not None:
        if sym in ticker_map:
            return ticker_map[sym]
        if sym.endswith("-USD") and sym[:-4] in ticker_map:
            return ticker_map[sym[:-4]]
        return sym
    return sym


def _extract_symbol(
    node: Dict[str, Any],
    ticker_map: Optional[Dict[str, str]] = None,
    candidate_symbol: Optional[str] = None,
) -> Optional[str]:
    ta = node.get("targetAsset")
    if isinstance(ta, dict) and ta.get("symbol"):
        return _resolve_symbol(ta["symbol"], ticker_map)
    if isinstance(ta, str) and ta.strip():
        return _resolve_symbol(ta, ticker_map)
    tas = node.get("targetAssets")
    if isinstance(tas, list) and tas:
        first = tas[0]
        if isinstance(first, dict) and first.get("symbol"):
            return _resolve_symbol(first["symbol"], ticker_map)
        if isinstance(first, str) and first.strip():
            return _resolve_symbol(first, ticker_map)
    if node.get("symbol"):
        return _resolve_symbol(node["symbol"], ticker_map)
    return candidate_symbol


def _extract_window_length(node: Dict[str, Any], default: int) -> int:
    w = node.get("window")
    if isinstance(w, dict) and w.get("length") is not None:
        return max(1, int(w["length"]))
    if isinstance(w, (int, float)):
        return max(1, int(w))
    for k in ("length", "period", "days", "minutes"):
        if node.get(k) is not None:
            return max(1, int(node[k]))
    return default


class _SimState:
    def __init__(self, initial_cash: float):
        self.initial_cash: float = float(initial_cash)
        self.cash: float = float(initial_cash)
        self.shares: Dict[str, float] = {}
        self.avg_cost: Dict[str, float] = {}
        self.pos_peak: Dict[str, float] = {}
        self.last_order_bar: Dict[Tuple[str, str], int] = {}
        self.last_order_day: Dict[Tuple[str, str], int] = {}
        self.last_any_order_bar: Dict[str, int] = {}
        self.last_any_order_day: Dict[str, int] = {}
        self.last_strategy_fired_bar: Dict[int, int] = {}
        self.last_strategy_fired_day: Dict[int, int] = {}
        self.num_trades: int = 0

    def update_peaks(self, store: PriceStore, t: int) -> None:
        for sym, qty in self.shares.items():
            if qty > 1e-12:
                px = float(store.get_series(sym, "close")[t])
                if math.isfinite(px) and px > self.pos_peak.get(sym, 0.0):
                    self.pos_peak[sym] = px

    def record_order(self, sym: str, side: str, bar_t: int, day_ord: int) -> None:
        s = side.lower()
        self.last_order_bar[(sym, s)] = bar_t
        self.last_order_bar[(sym, "any")] = bar_t
        self.last_order_day[(sym, s)] = day_ord
        self.last_order_day[(sym, "any")] = day_ord
        self.last_any_order_bar[s] = bar_t
        self.last_any_order_bar["any"] = bar_t
        self.last_any_order_day[s] = day_ord
        self.last_any_order_day["any"] = day_ord

    def position_value(self, symbol: str, store: PriceStore, t: int, field: str = "close") -> float:
        qty = self.shares.get(symbol, 0.0)
        if qty <= 1e-12:
            return 0.0
        px = store.get_series(symbol, field)[t]
        return float(qty * px) if math.isfinite(px) else 0.0

    def portfolio_value(self, store: PriceStore, t: int, field: str = "close") -> float:
        total = self.cash
        for sym, qty in self.shares.items():
            if qty > 1e-12:
                px = store.get_series(sym, field)[t]
                if math.isfinite(px):
                    total += qty * px
        return float(total)

    def position_pct_change(self, symbol: str, store: PriceStore, t: int) -> float:
        qty = self.shares.get(symbol, 0.0)
        cost = self.avg_cost.get(symbol, 0.0)
        if qty <= 1e-12 or cost <= 1e-12:
            return 0.0
        px = store.get_series(symbol, "close")[t]
        if not math.isfinite(px):
            return 0.0
        return float(((px - cost) / cost) * 100.0)

    def position_max_drawdown(self, symbol: str, store: PriceStore, t: int) -> float:
        """
        Matches NexusTrade SDK PositionMaxDrawdown (portfolio.py:3348):
        Returns 0 at a new high water mark; rises as price falls below peak,
        so it is NEVER negative. Range: >= 0 (percentage points).
        """
        qty = self.shares.get(symbol, 0.0)
        peak = self.pos_peak.get(symbol, 0.0)
        if qty <= 1e-12 or peak <= 1e-12:
            return 0.0
        px = store.get_series(symbol, "close")[t]
        if not math.isfinite(px):
            return 0.0
        return max(0.0, float(((peak - px) / peak) * 100.0))


def _eval_indicator(
    ind: Dict[str, Any],
    store: PriceStore,
    state: _SimState,
    t: int,
    strategy_idx: int,
    allowed_tickers: Optional[set[str]],
    ticker_map: Optional[Dict[str, str]],
    candidate_symbol: Optional[str] = None,
) -> float:
    itype = str(ind.get("type", "")).strip()
    if not itype:
        raise ValueError("Indicator missing 'type'")

    if itype == "Value":
        return float(ind["value"])

    if itype in ("Multiply", "Divide", "Add", "Subtract", "Plus", "Minus"):
        inds = ind.get("indicators")
        if isinstance(inds, list) and len(inds) == 2:
            lhs_node, rhs_node = inds[0], inds[1]
        else:
            lhs_node, rhs_node = ind["lhs"], ind["rhs"]
        lhs = _eval_indicator(lhs_node, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        rhs = _eval_indicator(rhs_node, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        if not (math.isfinite(lhs) and math.isfinite(rhs)):
            return float("nan")
        if itype == "Multiply":
            return lhs * rhs
        if itype in ("Add", "Plus"):
            return lhs + rhs
        if itype in ("Subtract", "Minus"):
            return lhs - rhs
        return lhs / rhs if abs(rhs) > 1e-12 else float("nan")

    if itype in ("CrossAbove", "CrossBelow"):
        if t == 0:
            return 0.0
        inds = ind.get("indicators")
        if isinstance(inds, list) and len(inds) == 2:
            lhs_node, rhs_node = inds[0], inds[1]
        else:
            lhs_node, rhs_node = ind["lhs"], ind["rhs"]
        cur_l = _eval_indicator(lhs_node, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        cur_r = _eval_indicator(rhs_node, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        prv_l = _eval_indicator(lhs_node, store, state, t - 1, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        prv_r = _eval_indicator(rhs_node, store, state, t - 1, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        if not (math.isfinite(cur_l) and math.isfinite(cur_r) and math.isfinite(prv_l) and math.isfinite(prv_r)):
            return 0.0
        if itype == "CrossAbove":
            return 1.0 if (prv_l <= prv_r and cur_l > cur_r) else 0.0
        return 1.0 if (prv_l >= prv_r and cur_l < cur_r) else 0.0

    if itype == "IndicatorWindowAgo":
        lag = _extract_window_length(ind, 1)
        if t - lag < 0:
            return float("nan")
        inds = ind.get("indicators")
        inner = inds[0] if (isinstance(inds, list) and inds) else (ind.get("indicator") or ind.get("lhs"))
        if not isinstance(inner, dict):
            raise ValueError("IndicatorWindowAgo missing nested indicator")
        return _eval_indicator(inner, store, state, t - lag, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)

    if itype == "PortfolioValue":
        return state.portfolio_value(store, t)

    if itype == "InitialValue":
        return float(state.initial_cash)

    if itype in ("BuyingPower", "Cash"):
        return state.cash

    if itype == "Index":
        metric = str(ind.get("metric", "VIX")).upper().strip()
        return float(store.index_level(metric)[t])

    if itype == "IndicatorSimpleMovingAverage":
        length = _extract_window_length(ind, 20)
        inds = ind.get("indicators")
        inner = inds[0] if (isinstance(inds, list) and inds) else (ind.get("indicator") or ind.get("operand") or ind.get("lhs"))
        if not isinstance(inner, dict):
            raise ValueError("IndicatorSimpleMovingAverage missing inner indicator")
        if t + 1 < length:
            return float("nan")
        vals = [
            _eval_indicator(inner, store, state, k, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
            for k in range(t - length + 1, t + 1)
        ]
        if any(not math.isfinite(v) for v in vals):
            return float("nan")
        return float(sum(vals) / length)

    if itype == "MinutesAfterOpen":
        return float(store.minutes_after_open[t])

    if itype == "MinutesUntilClose":
        return float(store.minutes_until_close[t])

    if itype == "DaysSinceStrategyFired":
        last = state.last_strategy_fired_day.get(strategy_idx)
        return float(1e9 if last is None else (int(store.day_ordinal[t]) - last))

    if itype == "MinutesSinceStrategyFired":
        last = state.last_strategy_fired_bar.get(strategy_idx)
        if last is None:
            return 1e9
        return float((t - last) if store.interval == "Minute" else (t - last) * 390)

    if itype == "NewTradingWeek":
        return float(store.is_new_week[t])

    sym = _extract_symbol(ind, ticker_map, candidate_symbol)
    if itype == "DaysSinceOrder":
        side = str(ind.get("side", "any")).lower()
        if sym is not None:
            last = state.last_order_day.get((sym, side))
        else:
            last = state.last_any_order_day.get(side)
        return float(1e9 if last is None else (int(store.day_ordinal[t]) - last))

    if itype == "MinutesSinceOrder":
        side = str(ind.get("side", "any")).lower()
        if sym is not None:
            last = state.last_order_bar.get((sym, side))
        else:
            last = state.last_any_order_bar.get(side)
        if last is None:
            return 1e9
        return float((t - last) if store.interval == "Minute" else (t - last) * 390)

    if itype in ("PositionValue", "PositionPercentChange", "PositionEntryPrice", "PositionMaxDrawdown"):
        tas = ind.get("targetAssets")
        syms: List[str] = []
        if isinstance(tas, list) and tas:
            for item in tas:
                s = _resolve_symbol(item["symbol"], ticker_map) if (isinstance(item, dict) and item.get("symbol")) else (_resolve_symbol(item, ticker_map) if isinstance(item, str) and item.strip() else None)
                if s is not None:
                    syms.append(s)
        elif sym is not None:
            syms = [sym]
        else:
            # Empty targetAssets = all currently held positions (NexusTrade "all positions")
            syms = [s for s, qty in state.shares.items() if qty > 1e-12]

        for s in syms:
            if allowed_tickers is not None and s not in allowed_tickers:
                raise ValueError(f"Ticker '{s}' is outside allowed universe")
            if s not in store.data:
                raise ValueError(f"Unknown ticker '{s}'")

        if itype == "PositionValue":
            return float(sum(state.position_value(s, store, t) for s in syms))
        if itype == "PositionPercentChange":
            if len(syms) == 1:
                return state.position_pct_change(syms[0], store, t)
            cost_basis = sum(state.shares.get(s, 0.0) * state.avg_cost.get(s, 0.0) for s in syms)
            if cost_basis <= 1e-12:
                return 0.0
            cur_val = sum(state.position_value(s, store, t) for s in syms)
            return float(((cur_val / cost_basis) - 1.0) * 100.0)
        if itype == "PositionEntryPrice":
            if not syms:
                return 0.0
            return float(state.avg_cost.get(syms[0], 0.0))
        if itype == "PositionMaxDrawdown":
            if not syms:
                return 0.0
            return float(max(state.position_max_drawdown(s, store, t) for s in syms))

    if sym is None:
        raise ValueError(f"Indicator '{itype}' requires targetAsset.symbol")
    if allowed_tickers is not None and sym not in allowed_tickers:
        raise ValueError(f"Ticker '{sym}' is outside allowed universe")
    if sym not in store.data:
        raise ValueError(f"Unknown ticker '{sym}'")

    if itype == "Price":
        field = str(ind.get("field", "close")).lower()
        return float(store.get_series(sym, field if field in ("open", "high", "low", "close") else "close")[t])
    if itype == "OpeningPrice":
        return float(store.get_series(sym, "open")[t])
    if itype == "PreviousClosingPrice":
        return float(store.get_series(sym, "close")[t - 1]) if t > 0 else float("nan")
    if itype == "Volume":
        return float(store.get_series(sym, "volume")[t])
    if itype == "VWAP":
        return float(store.vwap(sym)[t])
    if itype == "SimpleMovingAverage":
        field = str(ind.get("field", "close")).lower()
        return float(store.sma(sym, _extract_window_length(ind, 20), field)[t])
    if itype == "ExponentialMovingAverage":
        field = str(ind.get("field", "close")).lower()
        return float(store.ema(sym, _extract_window_length(ind, 20), field)[t])
    if itype == "PriceRateOfChange":
        return float(store.roc(sym, _extract_window_length(ind, 20))[t])
    if itype == "RelativeStrengthIndex":
        return float(store.rsi(sym, _extract_window_length(ind, 14))[t])
    if itype in ("PriceStandardDeviation", "PriceStdDev"):
        return float(store.price_stddev(sym, _extract_window_length(ind, 20))[t])
    if itype in ("Volatility", "StandardDeviation"):
        return float(store.volatility(sym, _extract_window_length(ind, 20))[t])
    if itype in ("ATR", "AverageTrueRange"):
        return float(store.atr(sym, _extract_window_length(ind, 14))[t])
    if itype == "BollingerBand":
        if "numStandardDeviations" in ind:
            num_std = float(ind["numStandardDeviations"])
        else:
            sd = float(ind.get("stdDev", ind.get("std_dev", 2.0)))
            band = str(ind.get("band", "upper")).lower()
            num_std = -sd if band == "lower" else (0.0 if band == "middle" else sd)
        return float(store.bollinger_signed(sym, _extract_window_length(ind, 20), num_std)[t])
    if itype == "MaxDrawdown":
        return float(store.rolling_max_drawdown(sym, _extract_window_length(ind, 252))[t])
    if itype == "MaximumPrice":
        return float(store.max_price(sym, _extract_window_length(ind, 20))[t])
    if itype == "MinimumPrice":
        return float(store.min_price(sym, _extract_window_length(ind, 20))[t])
    if itype in ("MovingAverageConvergenceDivergence", "MACD"):
        fast = int(ind.get("fastLength", ind.get("fast_length", 12)))
        slow = int(ind.get("slowLength", ind.get("slow_length", 26)))
        sig = int(ind.get("signalLength", ind.get("signal_length", 9)))
        line = str(ind.get("line", "macd"))
        return float(store.macd(sym, fast, slow, sig, line)[t])
    if itype == "Fundamental":
        metric = str(ind.get("metric", "")).strip()
        if not metric:
            raise ValueError("Fundamental indicator missing metric")
        return float(store.fundamental(sym, metric)[t])
    if itype in ("CompoundAnnualGrowthRate", "CAGR"):
        metric = str(ind.get("metric", "")).strip()
        years = int(round(float(ind.get("years", 3))))
        if not metric:
            raise ValueError("CompoundAnnualGrowthRate indicator missing metric")
        return float(store.cagr(sym, metric, years)[t])
    if itype == "StockReport":
        cadence = str(ind.get("cadence") or "Annual")
        return float(store.stock_report(sym, cadence)[t])

    raise ValueError(f"Unsupported indicator type: '{itype}'")


def _eval_condition(
    cond: Optional[Dict[str, Any]],
    store: PriceStore,
    state: _SimState,
    t: int,
    strategy_idx: int,
    allowed_tickers: Optional[set[str]],
    ticker_map: Optional[Dict[str, str]],
    candidate_symbol: Optional[str] = None,
) -> bool:
    if cond is None:
        return True
    ctype = str(cond.get("type", "")).strip()
    if ctype == "And":
        sub = cond.get("conditions") or []
        if not sub:
            return True
        return all(_eval_condition(c, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol) for c in sub)
    if ctype == "Or":
        sub = cond.get("conditions") or []
        if not sub:
            return False
        return any(_eval_condition(c, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol) for c in sub)
    if ctype in ("Base", "CrossAbove", "CrossBelow"):
        comp = str(cond.get("comparison", "")).strip()
        if ctype == "CrossAbove":
            comp = "crossAbove"
        elif ctype == "CrossBelow":
            comp = "crossBelow"
        if comp not in SUPPORTED_COMPARISONS:
            raise ValueError(f"Unsupported comparison: '{comp}'")
        if "lhs" in cond and "rhs" in cond:
            lhs_node, rhs_node = cond["lhs"], cond["rhs"]
        elif isinstance(cond.get("indicators"), list) and len(cond["indicators"]) >= 2:
            lhs_node, rhs_node = cond["indicators"][0], cond["indicators"][1]
        else:
            raise ValueError(f"Condition '{ctype}' missing lhs/rhs or indicators[0..1]")
        lhs = _eval_indicator(lhs_node, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        rhs = _eval_indicator(rhs_node, store, state, t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
        if not (math.isfinite(lhs) and math.isfinite(rhs)):
            return False
        if comp == "greaterThan":
            return lhs > rhs
        if comp == "greaterThanOrEqual":
            return lhs >= rhs
        if comp == "lessThan":
            return lhs < rhs
        if comp == "lessThanOrEqual":
            return lhs <= rhs
        if comp in ("equal", "equalTo"):
            return abs(lhs - rhs) <= 1e-9
        if comp in ("notEqual", "notEqualTo"):
            return abs(lhs - rhs) > 1e-9
        if comp in ("crossAbove", "crossBelow"):
            if t == 0:
                return False
            prev_lhs = _eval_indicator(lhs_node, store, state, t - 1, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
            prev_rhs = _eval_indicator(rhs_node, store, state, t - 1, strategy_idx, allowed_tickers, ticker_map, candidate_symbol)
            if not (math.isfinite(prev_lhs) and math.isfinite(prev_rhs)):
                return False
            if comp == "crossAbove":
                return prev_lhs <= prev_rhs and lhs > rhs
            return prev_lhs >= prev_rhs and lhs < rhs

    raise ValueError(f"Unsupported condition type: '{ctype}'")


def _resolve_dynamic_rebalance_universe(
    action: Dict[str, Any],
    allowed_tickers: Optional[set[str]],
    ticker_map: Optional[Dict[str, str]],
) -> List[str]:
    univ = action.get("universe")
    if isinstance(univ, list) and univ:
        out = []
        for item in univ:
            raw = item.get("symbol") if isinstance(item, dict) else item
            sym = _resolve_symbol(raw, ticker_map)
            if not sym:
                raise ValueError("DynamicRebalance universe asset missing symbol")
            out.append(sym)
        return out
    if allowed_tickers:
        return sorted(allowed_tickers)
    raise ValueError("DynamicRebalance requires explicit universe list")


def _compute_dynamic_rebalance_allocations(
    action: Dict[str, Any],
    store: PriceStore,
    state: _SimState,
    eval_t: int,
    strategy_idx: int,
    allowed_tickers: Optional[set[str]],
    ticker_map: Optional[Dict[str, str]],
) -> Dict[str, float]:
    """
    Evaluates NexusTrade SDK DynamicRebalance pipeline (Filter + SelectTop +
    weightIndicator + limit + deploymentPercent) at signal bar `eval_t` (zero lookahead).
    """
    candidates = _resolve_dynamic_rebalance_universe(action, allowed_tickers, ticker_map)
    pipeline = action.get("pipeline") or []

    for step in pipeline:
        stype = str(step.get("type", "")).strip()
        if stype == "Filter":
            cond = step.get("condition")
            kept = []
            for sym in candidates:
                if _eval_condition(cond, store, state, eval_t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol=sym):
                    kept.append(sym)
            candidates = kept
        elif stype == "SelectTop":
            metric = step.get("metric")
            lim = max(1, int(step.get("limit", len(candidates) or 1)))
            direction = str(step.get("direction", "Highest")).lower()
            scored = []
            for sym in candidates:
                val = _eval_indicator(metric, store, state, eval_t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol=sym)
                if math.isfinite(val):
                    scored.append((val, sym))
            scored.sort(key=lambda x: x[0], reverse=(direction != "lowest"))
            candidates = [sym for _, sym in scored[:lim]]
        elif stype == "SelectPercentile":
            metric = step.get("metric")
            pct = float(step.get("percentile", 50.0))
            direction = str(step.get("direction", "Highest")).lower()
            scored = []
            for sym in candidates:
                val = _eval_indicator(metric, store, state, eval_t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol=sym)
                if math.isfinite(val):
                    scored.append((val, sym))
            scored.sort(key=lambda x: x[0], reverse=(direction != "lowest"))
            k = max(1, int(math.ceil(len(scored) * max(0.0, min(100.0, pct)) / 100.0))) if scored else 0
            candidates = [sym for _, sym in scored[:k]]
        else:
            raise ValueError(f"Unsupported DynamicRebalance pipeline step '{stype}'")

    lim_top = action.get("limit")
    if lim_top is not None:
        candidates = candidates[: max(1, int(lim_top))]

    if not candidates:
        return {}

    deploy_node = action.get("deploymentPercent")
    if isinstance(deploy_node, dict):
        dep_pct = _eval_indicator(deploy_node, store, state, eval_t, strategy_idx, allowed_tickers, ticker_map)
        if not math.isfinite(dep_pct):
            dep_pct = 100.0
    elif deploy_node is not None:
        dep_pct = float(deploy_node)
    else:
        dep_pct = 100.0
    dep_frac = max(0.0, min(1.0, dep_pct / 100.0))

    weight_node = action.get("weightIndicator")
    raw_weights: Dict[str, float] = {}
    for sym in candidates:
        if isinstance(weight_node, dict):
            w = _eval_indicator(weight_node, store, state, eval_t, strategy_idx, allowed_tickers, ticker_map, candidate_symbol=sym)
            raw_weights[sym] = max(0.0, w) if math.isfinite(w) else 0.0
        else:
            raw_weights[sym] = 1.0

    total_w = sum(raw_weights.values())
    if total_w <= 1e-12:
        eq = dep_frac / len(candidates)
        return {sym: eq for sym in candidates}
    return {sym: dep_frac * (w / total_w) for sym, w in raw_weights.items() if w > 0}


def _validate_portfolio_spec(
    spec: Dict[str, Any],
    store: PriceStore,
    allowed_tickers: Optional[set[str]] = None,
    ticker_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    if not isinstance(spec, dict):
        raise ValueError("Portfolio spec must be a dict/JSON object")
    strategies = spec.get("strategies")
    if not isinstance(strategies, list) or len(strategies) == 0:
        raise ValueError("Portfolio spec must contain a non-empty 'strategies' array")
    if len(strategies) > 25:
        raise ValueError("Too many strategies (max 25)")

    for i, strat in enumerate(strategies):
        if not isinstance(strat, dict):
            raise ValueError(f"Strategy {i} must be an object")
        action = strat.get("action")
        if not isinstance(action, dict):
            raise ValueError(f"Strategy {i} missing 'action' object")
        atype = str(action.get("type", "")).strip()
        if atype not in SUPPORTED_ACTIONS:
            raise ValueError(f"Strategy {i} unsupported action type '{atype}'")
        if atype in ("Buy", "Sell"):
            sym = _extract_symbol(action, ticker_map)
            if not sym:
                raise ValueError(f"Strategy {i} {atype} missing targetAsset.symbol")
            if allowed_tickers is not None and sym not in allowed_tickers:
                raise ValueError(f"Strategy {i} ticker '{sym}' not in allowed universe")
            if sym not in store.data:
                raise ValueError(f"Strategy {i} unknown ticker '{sym}'")
            amt = action.get("amount")
            if not isinstance(amt, dict) or amt.get("amount") is None:
                raise ValueError(f"Strategy {i} {atype} missing amount object")
            if float(amt["amount"]) <= 0:
                raise ValueError(f"Strategy {i} amount must be > 0")
        elif atype == "Rebalance":
            allocs = action.get("allocations")
            if not isinstance(allocs, list) or not allocs:
                raise ValueError(f"Strategy {i} Rebalance missing non-empty 'allocations'")
            total_w = 0.0
            for a in allocs:
                sym = _resolve_symbol(a.get("symbol"), ticker_map)
                w = float(a.get("weight", 0.0))
                if not sym or sym not in store.data:
                    raise ValueError(f"Strategy {i} rebalance unknown ticker '{sym}'")
                if allowed_tickers is not None and sym not in allowed_tickers:
                    raise ValueError(f"Strategy {i} rebalance ticker '{sym}' not in allowed universe")
                if w < 0:
                    raise ValueError(f"Strategy {i} rebalance weight must be >= 0")
                total_w += w
            if total_w <= 0 or total_w > 1.0001:
                raise ValueError(f"Strategy {i} rebalance weights must sum in (0, 1.0], got {total_w}")
        else:  # DynamicRebalance (supports both static allocations or real SDK universe+pipeline)
            if isinstance(action.get("allocations"), list) and action["allocations"]:
                for a in action["allocations"]:
                    sym = _resolve_symbol(a.get("symbol"), ticker_map)
                    if not sym or sym not in store.data:
                        raise ValueError(f"Strategy {i} DynamicRebalance unknown ticker '{sym}'")
                    if allowed_tickers is not None and sym not in allowed_tickers:
                        raise ValueError(f"Strategy {i} DynamicRebalance ticker '{sym}' not in allowed universe")
            else:
                univ = _resolve_dynamic_rebalance_universe(action, allowed_tickers, ticker_map)
                for sym in univ:
                    if sym not in store.data:
                        raise ValueError(f"Strategy {i} DynamicRebalance unknown ticker '{sym}'")
                    if allowed_tickers is not None and sym not in allowed_tickers:
                        raise ValueError(f"Strategy {i} DynamicRebalance ticker '{sym}' not in allowed universe")

    return strategies


def _execute_target_allocations(
    allocs: Dict[str, float],
    store: PriceStore,
    state: _SimState,
    fill_t: int,
    fill_field: str,
    slippage_bps: float,
    strategy_idx: int,
) -> None:
    slip = slippage_bps / 10_000.0
    day_ord = int(store.day_ordinal[fill_t])
    pv = state.portfolio_value(store, fill_t, field=fill_field)
    if pv <= 0:
        return

    all_syms = sorted(set(state.shares.keys()) | set(allocs.keys()))
    traded_any = False
    for sym in all_syms:
        if fill_t > store.last_active_idx.get(sym, fill_t):
            continue
        px = float(store.get_series(sym, fill_field)[fill_t])
        if not (math.isfinite(px) and px > 0):
            continue
        cur_val = state.shares.get(sym, 0.0) * px
        target_val = pv * allocs.get(sym, 0.0)
        diff = target_val - cur_val
        if diff < -max(1.0, pv * 0.005):
            sell_px = px * (1.0 - slip)
            qty = min(state.shares.get(sym, 0.0), (-diff) / px)
            if qty > 1e-12:
                state.shares[sym] = max(0.0, state.shares[sym] - qty)
                if state.shares[sym] <= 1e-12:
                    state.shares[sym] = 0.0
                    state.avg_cost[sym] = 0.0
                    state.pos_peak[sym] = 0.0
                state.cash += qty * sell_px
                state.record_order(sym, "Sell", fill_t, day_ord)
                state.num_trades += 1
                traded_any = True

    for sym, w in allocs.items():
        if w <= 0:
            continue
        if fill_t > store.last_active_idx.get(sym, fill_t):
            continue
        px = float(store.get_series(sym, fill_field)[fill_t])
        if not (math.isfinite(px) and px > 0):
            continue
        cur_val = state.shares.get(sym, 0.0) * px
        target_val = pv * w
        diff = target_val - cur_val
        if diff > max(1.0, pv * 0.005):
            buy_px = px * (1.0 + slip)
            spend = min(diff, state.cash)
            if spend >= 1.0:
                qty = spend / buy_px
                old_qty = state.shares.get(sym, 0.0)
                old_cost = state.avg_cost.get(sym, 0.0)
                new_qty = old_qty + qty
                state.avg_cost[sym] = (old_qty * old_cost + qty * buy_px) / new_qty
                state.shares[sym] = new_qty
                state.pos_peak[sym] = max(state.pos_peak.get(sym, 0.0), buy_px)
                state.cash -= spend
                state.record_order(sym, "Buy", fill_t, day_ord)
                state.num_trades += 1
                traded_any = True

    if traded_any:
        state.last_strategy_fired_bar[strategy_idx] = fill_t
        state.last_strategy_fired_day[strategy_idx] = day_ord


def _execute_action(
    action: Dict[str, Any],
    precomputed_allocs: Optional[Dict[str, float]],
    store: PriceStore,
    state: _SimState,
    fill_t: int,
    fill_field: str,
    slippage_bps: float,
    strategy_idx: int,
    ticker_map: Optional[Dict[str, str]],
) -> None:
    atype = str(action["type"]).strip()
    slip = slippage_bps / 10_000.0
    day_ord = int(store.day_ordinal[fill_t])

    if atype == "Buy":
        sym = _extract_symbol(action, ticker_map)
        assert sym is not None
        if fill_t > store.last_active_idx.get(sym, fill_t):
            return
        px = float(store.get_series(sym, fill_field)[fill_t])
        if not (math.isfinite(px) and px > 0):
            return
        fill_px = px * (1.0 + slip)
        amt_obj = action["amount"]
        amt_type = str(amt_obj.get("type", "percent of portfolio")).lower().strip()
        amt_val = float(amt_obj["amount"])

        pv = state.portfolio_value(store, fill_t, field=fill_field)
        if amt_type == "percent of portfolio":
            target_dollars = pv * (amt_val / 100.0)
        elif amt_type == "percent of buying power":
            target_dollars = state.cash * (amt_val / 100.0)
        elif amt_type in ("percent of position", "percent of current position", "percent of current positions"):
            target_dollars = state.position_value(sym, store, fill_t, field=fill_field) * (amt_val / 100.0)
        elif amt_type == "dollars":
            target_dollars = amt_val
        elif amt_type == "number of assets":
            target_dollars = amt_val * fill_px
        else:
            raise ValueError(f"Unsupported Buy amount type '{amt_type}'")

        spend = min(max(0.0, target_dollars), state.cash)
        if spend < 1.0:
            return
        qty = spend / fill_px
        old_qty = state.shares.get(sym, 0.0)
        old_cost = state.avg_cost.get(sym, 0.0)
        new_qty = old_qty + qty
        state.avg_cost[sym] = (old_qty * old_cost + qty * fill_px) / new_qty
        state.shares[sym] = new_qty
        state.pos_peak[sym] = max(state.pos_peak.get(sym, 0.0), fill_px)
        state.cash -= spend
        state.record_order(sym, "Buy", fill_t, day_ord)
        state.last_strategy_fired_bar[strategy_idx] = fill_t
        state.last_strategy_fired_day[strategy_idx] = day_ord
        state.num_trades += 1
        return

    if atype == "Sell":
        sym = _extract_symbol(action, ticker_map)
        assert sym is not None
        if fill_t > store.last_active_idx.get(sym, fill_t):
            return
        held = state.shares.get(sym, 0.0)
        if held <= 1e-12:
            return
        px = float(store.get_series(sym, fill_field)[fill_t])
        if not (math.isfinite(px) and px > 0):
            return
        fill_px = px * (1.0 - slip)
        amt_obj = action["amount"]
        amt_type = str(amt_obj.get("type", "percent of position")).lower().strip()
        amt_val = float(amt_obj["amount"])

        if amt_type in ("percent of position", "percent of current position", "percent of current positions"):
            qty = held * min(1.0, max(0.0, amt_val / 100.0))
        elif amt_type == "percent of portfolio":
            pv = state.portfolio_value(store, fill_t, field=fill_field)
            qty = min(held, (pv * (amt_val / 100.0)) / fill_px)
        elif amt_type == "percent of buying power":
            qty = min(held, (state.cash * (amt_val / 100.0)) / fill_px)
        elif amt_type == "dollars":
            qty = min(held, amt_val / fill_px)
        elif amt_type == "number of assets":
            qty = min(held, amt_val)
        else:
            raise ValueError(f"Unsupported Sell amount type '{amt_type}'")

        if qty * fill_px < 1.0 and qty < held * 0.999:
            return
        state.shares[sym] = max(0.0, held - qty)
        if state.shares[sym] <= 1e-12:
            state.shares[sym] = 0.0
            state.avg_cost[sym] = 0.0
            state.pos_peak[sym] = 0.0
        state.cash += qty * fill_px
        state.record_order(sym, "Sell", fill_t, day_ord)
        state.last_strategy_fired_bar[strategy_idx] = fill_t
        state.last_strategy_fired_day[strategy_idx] = day_ord
        state.num_trades += 1
        return

    if atype in ("Rebalance", "DynamicRebalance"):
        if precomputed_allocs is not None:
            allocs = precomputed_allocs
        else:
            allocs = {}
            for a in action.get("allocations", []):
                sym = _resolve_symbol(a["symbol"], ticker_map)
                assert sym is not None
                allocs[sym] = allocs.get(sym, 0.0) + float(a["weight"])
        _execute_target_allocations(allocs, store, state, fill_t, fill_field, slippage_bps, strategy_idx)


def compute_equal_weight_bh_return(
    store: PriceStore,
    tickers: Sequence[str],
    t_start: int,
    t_end: int,
) -> float:
    rets = []
    for raw in tickers:
        sym = raw.upper().strip()
        if sym in store.data:
            s = store.get_series(sym, "close")[t_start : t_end + 1]
            if len(s) >= 2 and math.isfinite(s[0]) and math.isfinite(s[-1]) and s[0] > 0:
                rets.append(((s[-1] - s[0]) / s[0]) * 100.0)
    return float(np.mean(rets)) if rets else 0.0


def run_backtest(
    spec: Dict[str, Any] | str,
    store: PriceStore,
    start_date: str,
    end_date: str,
    *,
    benchmark_symbol: str = "SPY",
    benchmark_tickers: Optional[Sequence[str]] = None,
    allowed_tickers: Optional[Sequence[str]] = None,
    ticker_map: Optional[Dict[str, str]] = None,
    execution: str = "next_open",
    slippage_bps: float = 5.0,
    risk_free_annual_pct: float = 0.0,
    score_mode: str = "uncapped_v2",
) -> BacktestResult:
    try:
        parsed = json.loads(spec) if isinstance(spec, str) else spec
    except Exception as exc:
        return _invalid_result(f"JSON parse error: {exc}", store.interval, start_date, end_date)

    norm_map: Optional[Dict[str, str]] = None
    if ticker_map is not None:
        norm_map = {k.upper().strip(): v.upper().strip() for k, v in ticker_map.items()}

    allowed_set = {t.upper().strip() for t in allowed_tickers} if allowed_tickers is not None else None
    if allowed_set is None and norm_map is not None:
        allowed_set = set(norm_map.values())

    try:
        strategies = _validate_portfolio_spec(parsed, store, allowed_set, norm_map)
        t_start, t_end = store.slice_indices(start_date, end_date)
    except Exception as exc:
        return _invalid_result(str(exc), store.interval, start_date, end_date)

    initial_val = float(parsed.get("initialValue", 10_000.0))
    if not (math.isfinite(initial_val) and initial_val > 0):
        return _invalid_result("initialValue must be positive", store.interval, start_date, end_date)

    state = _SimState(initial_val)
    n_bars = t_end - t_start + 1
    equity = np.empty(n_bars, dtype=np.float64)
    cash_fracs = np.empty(n_bars, dtype=np.float64)
    daily_eq_list: List[float] = []

    # Pending items carry (strategy_idx, action, precomputed_allocs_from_signal_bar)
    pending_actions: List[Tuple[int, Dict[str, Any], Optional[Dict[str, float]]]] = []
    fill_field = "open" if execution == "next_open" else "close"

    try:
        for i, t in enumerate(range(t_start, t_end + 1)):
            # Auto-cash-settle any position whose ticker delisted before bar t (prevents frozen-price trading)
            for sym, qty in list(state.shares.items()):
                if qty > 1e-12 and t > store.last_active_idx.get(sym, t):
                    px_last = float(store.get_series(sym, "close")[store.last_active_idx[sym]])
                    if math.isfinite(px_last) and px_last > 0:
                        state.cash += qty * px_last
                    state.shares[sym] = 0.0
                    state.avg_cost[sym] = 0.0
                    state.pos_peak[sym] = 0.0

            if execution == "next_open" and pending_actions:
                for s_idx, act, pre_allocs in pending_actions:
                    _execute_action(act, pre_allocs, store, state, t, fill_field, slippage_bps, s_idx, norm_map)
                pending_actions.clear()

            state.update_peaks(store, t)

            triggered: List[Tuple[int, Dict[str, Any], Optional[Dict[str, float]]]] = []
            for s_idx, strat in enumerate(strategies):
                if _eval_condition(strat.get("condition"), store, state, t, s_idx, allowed_set, norm_map):
                    act = strat["action"]
                    pre_allocs = None
                    if act.get("type") == "DynamicRebalance" and not act.get("allocations"):
                        pre_allocs = _compute_dynamic_rebalance_allocations(
                            act, store, state, t, s_idx, allowed_set, norm_map
                        )
                    triggered.append((s_idx, act, pre_allocs))

            if execution == "same_close":
                for s_idx, act, pre_allocs in triggered:
                    _execute_action(act, pre_allocs, store, state, t, "close", slippage_bps, s_idx, norm_map)
            else:
                pending_actions = triggered

            pv = state.portfolio_value(store, t)
            equity[i] = pv
            cash_fracs[i] = state.cash / pv if pv > 0 else 1.0
            if store.is_day_end[t] or t == t_end:
                daily_eq_list.append(pv)
    except Exception as exc:
        return _invalid_result(f"Evaluation error: {exc}", store.interval, start_date, end_date)

    daily_eq_arr = np.asarray(daily_eq_list, dtype=np.float64)
    pct_change, sharpe, sortino, max_dd = compute_equity_statistics(
        equity,
        daily_equity=daily_eq_arr if store.interval == "Minute" else None,
        risk_free_annual_pct=risk_free_annual_pct,
        periods_per_year=store.periods_per_year,
    )
    # Ulcer Index (RMS of % drawdown across equity curve) & Ulcer Performance Index (Martin Ratio)
    eq_u = daily_eq_arr if (store.interval == "Minute" and len(daily_eq_arr) >= 2) else equity
    if len(eq_u) >= 2 and eq_u[0] > 0:
        rmax_u = np.maximum.accumulate(eq_u)
        dds_u = np.where(rmax_u > 0, (rmax_u - eq_u) / rmax_u * 100.0, 0.0)
        ulcer_idx = float(math.sqrt(float(np.mean(dds_u * dds_u))))
        years_u = max(1e-6, (len(eq_u) - 1) / float(store.periods_per_year))
        total_mult = max(1e-9, float(eq_u[-1] / eq_u[0]))
        cagr_pct = (total_mult ** (1.0 / years_u) - 1.0) * 100.0
        ulcer_perf_idx = float((cagr_pct - risk_free_annual_pct) / max(ulcer_idx, 0.5)) if ulcer_idx > 1e-6 else 0.0
    else:
        ulcer_idx, ulcer_perf_idx = 0.0, 0.0

    spy_pct = compute_equal_weight_bh_return(store, [benchmark_symbol], t_start, t_end)
    bench_syms = (
        list(benchmark_tickers)
        if benchmark_tickers is not None
        else (sorted(allowed_set) if allowed_set else [benchmark_symbol])
    )
    bench_pct = compute_equal_weight_bh_return(store, bench_syms, t_start, t_end)

    # Diagnostic daily-return correlation & exact same-basket B&H Sortino
    bh_daily_corr = 0.0
    bh_sortino = 0.0
    try:
        eq_seq = daily_eq_arr if store.interval == "Minute" else equity
        if len(eq_seq) >= 5:
            bh_curves = []
            for raw in bench_syms:
                sym = raw.upper().strip()
                if sym in store.data:
                    s_full = store.get_series(sym, "close")[t_start : t_end + 1]
                    s_day = s_full[store.is_day_end[t_start : t_end + 1]] if store.interval == "Minute" else s_full
                    if len(s_day) == len(eq_seq) and math.isfinite(s_day[0]) and s_day[0] > 0:
                        bh_curves.append(s_day / s_day[0])
            if bh_curves:
                bh_eq = np.mean(np.vstack(bh_curves), axis=0)
                _, _, bh_sortino_val, _ = compute_equity_statistics(
                    bh_eq,
                    risk_free_annual_pct=risk_free_annual_pct,
                    periods_per_year=store.periods_per_year,
                )
                if math.isfinite(bh_sortino_val):
                    bh_sortino = float(bh_sortino_val)
                r_st = np.diff(eq_seq) / np.where(eq_seq[:-1] > 0, eq_seq[:-1], np.nan)
                r_bh = np.diff(bh_eq) / np.where(bh_eq[:-1] > 0, bh_eq[:-1], np.nan)
                ok = np.isfinite(r_st) & np.isfinite(r_bh)
                if int(np.sum(ok)) >= 5 and float(np.std(r_st[ok])) > 1e-12 and float(np.std(r_bh[ok])) > 1e-12:
                    bh_daily_corr = float(np.corrcoef(r_st[ok], r_bh[ok])[0, 1])
    except Exception:
        bh_daily_corr = 0.0

    alpha_pct = pct_change - bench_pct
    avg_cash = float(np.mean(cash_fracs))
    score = compute_oos_backtest_score(
        sortino_ratio=sortino,
        alpha_pct=alpha_pct,
        max_drawdown=max_dd,
        percent_change=pct_change,
        benchmark_percent_change=bench_pct,
        num_trades=state.num_trades,
        avg_cash_fraction=avg_cash,
        benchmark_sortino=bh_sortino,
        score_mode=score_mode,
    )

    return BacktestResult(
        valid=True,
        error=None,
        interval=store.interval,
        initial_value=initial_val,
        final_value=float(equity[-1]),
        percent_change=pct_change,
        benchmark_percent_change=bench_pct,
        spy_percent_change=spy_pct,
        alpha_pct=alpha_pct,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        num_trades=state.num_trades,
        avg_cash_fraction=avg_cash,
        score=score,
        start_date=str(store.dates[t_start].date()),
        end_date=str(store.dates[t_end].date()),
        bars=n_bars,
        trading_days=len(daily_eq_list),
        bh_daily_corr=bh_daily_corr,
        ulcer_index=ulcer_idx,
        ulcer_performance_index=ulcer_perf_idx,
    )


def run_multi_window_backtest(
    spec: Dict[str, Any] | str,
    store: PriceStore,
    windows: Sequence[Tuple[str, str]],
    *,
    benchmark_symbol: str = "SPY",
    benchmark_tickers: Optional[Sequence[str]] = None,
    allowed_tickers: Optional[Sequence[str]] = None,
    ticker_map: Optional[Dict[str, str]] = None,
    execution: str = "next_open",
    slippage_bps: float = 5.0,
    variance_penalty: float = 0.15,
    score_mode: str = "uncapped_v2",
) -> Dict[str, Any]:
    results: List[BacktestResult] = [
        run_backtest(
            spec,
            store,
            w_start,
            w_end,
            benchmark_symbol=benchmark_symbol,
            benchmark_tickers=benchmark_tickers,
            allowed_tickers=allowed_tickers,
            ticker_map=ticker_map,
            execution=execution,
            slippage_bps=slippage_bps,
            score_mode=score_mode,
        )
        for w_start, w_end in windows
    ]
    if not all(r.valid for r in results):
        first_err = next((r.error for r in results if not r.valid), "invalid")
        err_score = -1.0 if score_mode == "legacy_r1" else -2.50
        return {
            "valid": False,
            "error": first_err,
            "interval": store.interval,
            "aggregate_score": err_score,
            "mean_score": err_score,
            "std_score": 0.0,
            "mean_sortino": -1.0,
            "mean_alpha_pct": 0.0,
            "mean_max_drawdown": 0.0,
            "mean_bh_daily_corr": 0.0,
            "windows": [r.to_dict() for r in results],
        }

    scores = np.array([r.score for r in results], dtype=np.float64)
    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))
    agg = mean_score - variance_penalty * std_score
    return {
        "valid": True,
        "error": None,
        "interval": store.interval,
        "aggregate_score": round(float(agg), 6),
        "mean_score": round(mean_score, 6),
        "std_score": round(std_score, 6),
        "mean_sortino": round(float(np.mean([r.sortino_ratio for r in results])), 4),
        "mean_alpha_pct": round(float(np.mean([r.alpha_pct for r in results])), 4),
        "mean_max_drawdown": round(float(np.mean([r.max_drawdown for r in results])), 4),
        "mean_bh_daily_corr": round(float(np.mean([r.bh_daily_corr for r in results])), 4),
        "windows": [r.to_dict() for r in results],
    }


def run_sdk_multi_window_backtest(
    sdk_code_or_response: str,
    store: PriceStore,
    windows: Sequence[Tuple[str, str]],
    *,
    benchmark_symbol: str = "SPY",
    benchmark_tickers: Optional[Sequence[str]] = None,
    allowed_tickers: Optional[Sequence[str]] = None,
    ticker_map: Optional[Dict[str, str]] = None,
    execution: str = "next_open",
    slippage_bps: float = 5.0,
    variance_penalty: float = 0.15,
    isolated: bool = True,
    score_mode: str = "uncapped_v2",
    max_ast_nodes: Optional[int] = None,
    max_statements: Optional[int] = None,
    disallow_sidecars: bool = False,
) -> Dict[str, Any]:
    """Compiles a model-generated NexusTrade Python SDK script via zero-exec AST interpreter and runs multi-window backtest."""
    from ntSdkAdapter import compile_nt_sdk_isolated, compile_nt_sdk_to_portfolio_dict

    if isolated:
        portfolio_dict, err = compile_nt_sdk_isolated(
            sdk_code_or_response,
            max_ast_nodes=max_ast_nodes,
            max_statements=max_statements,
            disallow_sidecars=disallow_sidecars,
        )
    else:
        portfolio_dict, err = compile_nt_sdk_to_portfolio_dict(
            sdk_code_or_response,
            max_ast_nodes=max_ast_nodes,
            max_statements=max_statements,
            disallow_sidecars=disallow_sidecars,
        )
    if err is not None or portfolio_dict is None:
        err_score = -1.0 if score_mode == "legacy_r1" else -2.75
        return {
            "compiled": False,
            "valid": False,
            "error": err or "SDK compilation failed",
            "interval": store.interval,
            "aggregate_score": err_score,
            "mean_score": err_score,
            "std_score": 0.0,
            "mean_sortino": -1.0,
            "mean_alpha_pct": 0.0,
            "mean_max_drawdown": 0.0,
            "mean_bh_daily_corr": 0.0,
            "windows": [],
        }
    res = run_multi_window_backtest(
        portfolio_dict,
        store,
        windows,
        benchmark_symbol=benchmark_symbol,
        benchmark_tickers=benchmark_tickers,
        allowed_tickers=allowed_tickers,
        ticker_map=ticker_map,
        execution=execution,
        slippage_bps=slippage_bps,
        variance_penalty=variance_penalty,
        score_mode=score_mode,
    )
    res["compiled"] = True
    return res


def _invalid_result(err: str, interval: str, start_date: str, end_date: str) -> BacktestResult:
    return BacktestResult(
        valid=False,
        error=err,
        interval=interval,
        initial_value=0.0,
        final_value=0.0,
        percent_change=0.0,
        benchmark_percent_change=0.0,
        spy_percent_change=0.0,
        alpha_pct=0.0,
        sharpe_ratio=-1.0,
        sortino_ratio=-1.0,
        max_drawdown=0.0,
        num_trades=0,
        avg_cash_fraction=1.0,
        score=-1.0,
        start_date=start_date,
        end_date=end_date,
        bars=0,
        trading_days=0,
    )
