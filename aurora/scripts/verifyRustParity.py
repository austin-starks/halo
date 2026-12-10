#!/usr/bin/env python3
"""
Rust Parity Verification: compares simpleBacktester.py (on frozen IEX Daily OHLCV)
against real NexusTrade Rust engine runs in backtest_corpus/runs.parquet + strategies.parquet.

Selects clean daily equity/ETF strategies whose tickers lie inside our 48-ticker
IEX Daily bundle, whose dates lie inside 2022-03-07..2026-11-24, and whose actions &
indicators are purely daily-OHLC Buy/Sell (no options, fundamentals, disclosures, or
intraday). Runs each real strategy JSON through simpleBacktester.py and reports
Spearman rank correlation and Pearson correlation on percent_change, max_drawdown,
and sortino_ratio vs. Rust's recorded outputs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from simpleBacktester import PriceStore, run_backtest


CORPUS_DIR = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "backtest_corpus"
DAILY_PARQUET = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "ohlc/iex_daily_ohlcv_48_unbiased.parquet"
OUT_REPORT = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "eval/rust_parity_report.json"

SUPPORTED_INDICATORS = {
    "Value", "Price", "OpeningPrice", "PreviousClosingPrice", "Volume",
    "SimpleMovingAverage", "ExponentialMovingAverage", "PriceRateOfChange",
    "RelativeStrengthIndex", "BollingerBand", "AverageTrueRange", "ATR",
    "PriceStandardDeviation", "PriceStdDev", "Volatility", "StandardDeviation",
    "MaxDrawdown", "MaximumPrice", "MinimumPrice",
    "CrossAbove", "CrossBelow", "Plus", "Minus", "Multiply", "Divide", "Add", "Subtract",
    "IndicatorWindowAgo", "PositionValue", "PositionPercentChange", "PositionEntryPrice",
    "PositionMaxDrawdown", "PortfolioValue", "BuyingPower", "Cash",
    "DaysSinceOrder", "DaysSinceStrategyFired", "NewTradingWeek",
}


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    store = PriceStore.from_parquet(str(DAILY_PARQUET), interval="Day")
    avail_tickers = set(store.tickers)
    min_d = store.dates[0]
    max_d = store.dates[-1]

    runs = pd.read_parquet(
        CORPUS_DIR / "runs.parquet",
        columns=[
            "backtest_uuid", "experiment_id", "start_date", "end_date", "duration_days",
            "interval", "has_options", "starting_cash", "tickers", "n_strategies",
            "traded", "percent_change", "sortino_ratio", "max_drawdown", "risk_free_rate",
            "distinct_indicator_types", "distinct_action_types",
        ],
    )
    runs["sd"] = pd.to_datetime(runs["start_date"], errors="coerce")
    runs["ed"] = pd.to_datetime(runs["end_date"], errors="coerce")

    def parse_list(val: Any) -> List[str]:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return []
        if isinstance(val, (list, tuple, np.ndarray)):
            return [str(v).strip() for v in val if str(v).strip()]
        return [s.strip() for s in str(val).split(",") if s.strip()]

    # Filter to clean daily non-option runs inside our IEX date range & 48-ticker universe
    cand_rows = []
    seen_exp = set()
    for _, r in runs.iterrows():
        if r["interval"] != "Day" or r["has_options"] or not r["traded"]:
            continue
        if pd.isna(r["sd"]) or pd.isna(r["ed"]) or r["sd"] < min_d or r["ed"] > max_d:
            continue
        if r["duration_days"] < 180 or r["n_strategies"] < 1 or r["n_strategies"] > 10:
            continue
        if not (math.isfinite(float(r["percent_change"])) and math.isfinite(float(r["sortino_ratio"]))):
            continue
        tlist = [t.upper() for t in parse_list(r["tickers"])]
        if not tlist or not set(tlist).issubset(avail_tickers):
            continue
        acts = set(parse_list(r["distinct_action_types"]))
        if not acts or not acts.issubset({"Buy", "Sell"}):
            continue
        inds = set(parse_list(r["distinct_indicator_types"]))
        if not inds or not inds.issubset(SUPPORTED_INDICATORS):
            continue
        if r["experiment_id"] in seen_exp:
            continue
        seen_exp.add(r["experiment_id"])
        cand_rows.append(r)
        if len(cand_rows) >= 250:
            break

    print(f"Found {len(cand_rows)} clean daily-OHLC candidate runs in corpus inside our 48-ticker IEX window")
    if not cand_rows:
        print("No matching runs found!")
        return 1

    buuids = {r["backtest_uuid"] for r in cand_rows}
    strats = pd.read_parquet(
        CORPUS_DIR / "strategies.parquet",
        columns=["backtest_uuid", "strategy_idx", "action_payload", "condition_tree"],
    )
    strats = strats[strats["backtest_uuid"].isin(buuids)].sort_values(["backtest_uuid", "strategy_idx"])
    strat_map: Dict[str, List[Dict[str, Any]]] = {}
    for _, sr in strats.iterrows():
        try:
            act = json.loads(sr["action_payload"])
            cond = json.loads(sr["condition_tree"]) if pd.notna(sr["condition_tree"]) else None
            strat_map.setdefault(sr["backtest_uuid"], []).append({
                "name": f"s_{sr['strategy_idx']}",
                "action": act,
                "condition": cond,
            })
        except Exception:
            continue

    compared = []
    errors: Dict[str, int] = {}
    seen_sig = set()
    for r in cand_rows:
        buuid = r["backtest_uuid"]
        slist = strat_map.get(buuid)
        if not slist:
            continue
        # Deduplicate identical strategies AND identical (tickers, window, rust_ret, rust_sortino)
        # so repeated B&H runs with different Mongo _ids never inflate correlation
        sig = (
            tuple(sorted(parse_list(r["tickers"]))),
            str(r["sd"].date()),
            str(r["ed"].date()),
            round(float(r["percent_change"]), 4),
            round(float(r["sortino_ratio"]), 4),
        )
        if sig in seen_sig:
            continue
        seen_sig.add(sig)

        spec = {"initialValue": float(r["starting_cash"] or 10000.0), "strategies": slist}
        rf = float(r["risk_free_rate"]) if pd.notna(r["risk_free_rate"]) else 0.0
        res_close = run_backtest(
            spec, store, str(r["sd"].date()), str(r["ed"].date()),
            execution="same_close", slippage_bps=0.0, risk_free_annual_pct=rf,
        )
        res_open = run_backtest(
            spec, store, str(r["sd"].date()), str(r["ed"].date()),
            execution="next_open", slippage_bps=5.0, risk_free_annual_pct=rf,
        )
        if not res_open.valid:
            key = (res_open.error or "unknown")[:60]
            errors[key] = errors.get(key, 0) + 1
            continue
        compared.append({
            "backtest_uuid": buuid,
            "start": str(r["sd"].date()),
            "end": str(r["ed"].date()),
            "tickers": parse_list(r["tickers"]),
            "rust_ret": float(r["percent_change"]),
            "py_close_ret": res_close.percent_change,
            "py_open_ret": res_open.percent_change,
            "rust_sortino": float(r["sortino_ratio"]),
            "py_close_sortino": res_close.sortino_ratio,
            "py_open_sortino": res_open.sortino_ratio,
            "rust_dd": abs(float(r["max_drawdown"])),
            "py_close_dd": abs(res_close.max_drawdown),
            "py_open_dd": abs(res_open.max_drawdown),
            "py_close_trades": res_close.num_trades,
            "py_open_trades": res_open.num_trades,
        })

    print(f"Successfully replayed {len(compared)} unique real Rust OHLC strategies (skipped errors: {errors})")
    if len(compared) < 10:
        print("Too few replayed strategies for parity correlation!")
        return 1

    cdf = pd.DataFrame(compared)
    n_zero_open = int((cdf["py_open_trades"] == 0).sum())
    n_zero_close = int((cdf["py_close_trades"] == 0).sum())
    active_open = cdf[cdf["py_open_trades"] > 0]
    active_close = cdf[cdf["py_close_trades"] > 0]

    def metrics_block(df: pd.DataFrame, mode: str) -> Dict[str, Any]:
        ret_col = f"py_{mode}_ret"
        sort_col = f"py_{mode}_sortino"
        dd_col = f"py_{mode}_dd"
        sign_disagree = float(np.mean((df["rust_ret"] > 0) != (df[ret_col] > 0)))
        return {
            "n": len(df),
            "return_spearman": round(spearman(df["rust_ret"].to_numpy(), df[ret_col].to_numpy()), 4),
            "return_pearson": round(float(np.corrcoef(df["rust_ret"], df[ret_col])[0, 1]), 4),
            "sortino_spearman": round(spearman(df["rust_sortino"].to_numpy(), df[sort_col].to_numpy()), 4),
            "max_dd_spearman": round(spearman(df["rust_dd"].to_numpy(), df[dd_col].to_numpy()), 4),
            "median_abs_return_diff_pct": round(float(np.median(np.abs(df["rust_ret"] - df[ret_col]))), 2),
            "profit_sign_disagreement_rate": round(sign_disagree, 4),
        }

    report = {
        "n_unique_replayed": len(cdf),
        "n_skipped_errors": int(sum(errors.values())),
        "n_rust_traded_but_py_zero_next_open": n_zero_open,
        "n_rust_traded_but_py_zero_same_close": n_zero_close,
        "skipped_errors": errors,
        "all_replayed_next_open_5bps": metrics_block(cdf, "open"),
        "all_replayed_same_close_0bps": metrics_block(cdf, "close"),
        "active_only_next_open_5bps": metrics_block(active_open, "open"),
        "active_only_same_close_0bps": metrics_block(active_close, "close"),
        "sample_rows": compared[:8],
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== RUST PARITY REPORT ===")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
