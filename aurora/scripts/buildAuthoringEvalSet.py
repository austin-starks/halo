#!/usr/bin/env python3
"""
Builds the 100-prompt held-out NexusTrade Python SDK Strategy Authoring eval set
(75 Daily across E1/E2/E3 + 25 Minute across M_E1/M_E2/M_E3) and evaluates exact
reference baselines (Same-Basket Buy-and-Hold, SPY Buy-and-Hold, Random Valid Strategy)
with 5 / 10 / 20 bps slippage sensitivity and 95% bootstrap confidence intervals.

Controls enforced:
- ZERO bond ETFs (avoids price-only bond interest distortion; equity price-only gap disclosed).
- Ultra-dense Q5 non-bond ETFs for 1-Minute eval (all rank #13-#319, no DIA/SLV/HYG gaps).
- Strictly coarse sector/beta ASSET_ROLES (no leaky single-company descriptions).
- Unbiased random.Random(42) Universe B stocks + Same-Basket Equal-Weight Buy-and-Hold.
"""

from __future__ import annotations

import json
import random
import time
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from ntSdkAdapter import SDK_SPEC_DAILY, SDK_SPEC_MINUTE
from simpleBacktester import PriceStore, run_multi_window_backtest


OHLC_DIR = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "ohlc"
DAILY_PARQUET = OHLC_DIR / "iex_daily_ohlcv_48_unbiased.parquet"
MINUTE_PARQUET = OHLC_DIR / "iex_1min_ohlcv_12_windows.parquet"
OUT_DIR = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "eval"
OUT_PROMPTS = OUT_DIR / "authoring_eval_100.jsonl"
OUT_BASELINES = OUT_DIR / "authoring_eval_100_baselines.json"

DAILY_EVAL_WINDOWS = [
    ("2024-07-01", "2025-04-30"),  # E1: Yen-carry + tariff vol shock
    ("2025-05-01", "2026-02-27"),  # E2: Post-shock rebound & rotation
    ("2026-03-02", "2026-11-24"),  # E3: 2026 choppy regime (disclosed SFT Jul-Nov overlap)
]
MINUTE_EVAL_WINDOWS = [
    ("2024-08-01", "2024-08-30"),  # M_E1: Aug 2024 Yen crash & rebound
    ("2025-04-01", "2025-04-30"),  # M_E2: Apr 2025 tariff shock & whipsaw
    ("2026-10-01", "2026-10-30"),  # M_E3: Oct 2026 recent regime
]

# Strictly coarse sector + beta labels (zero company-identifying clues!)
ASSET_ROLES: Dict[str, str] = {
    # Universe A (seen tickers, unseen E1/E2/E3 future windows)
    "SPY": "broad U.S. equity ETF (medium beta)",
    "QQQ": "growth equity index ETF (higher beta)",
    "GLD": "precious metals commodity ETF (low equity beta)",
    "SMH": "cyclical tech sub-sector ETF (high beta)",
    "XLK": "technology sector ETF (higher beta)",
    "XLF": "financials sector ETF (medium beta)",
    "XLE": "energy sector ETF (cyclical)",
    "XLV": "healthcare sector ETF (defensive)",
    "XLI": "industrials sector ETF (cyclical)",
    "XLP": "consumer staples sector ETF (defensive)",
    "AAPL": "large-cap technology equity (medium-high beta)",
    "MSFT": "large-cap technology equity (medium-high beta)",
    "NVDA": "large-cap technology equity (high beta)",
    "AMZN": "large-cap consumer/tech equity (higher beta)",
    "GOOGL": "large-cap communications/tech equity (medium-high beta)",
    "JPM": "large-cap financials equity (medium beta)",
    "XOM": "large-cap energy equity (cyclical)",
    "WMT": "large-cap consumer staples equity (defensive)",
    "JNJ": "large-cap healthcare equity (defensive)",
    "AVGO": "large-cap technology equity (high beta)",
    "HD": "large-cap consumer cyclical equity (medium beta)",
    "PG": "large-cap consumer staples equity (defensive)",
    "COST": "large-cap consumer defensive equity (medium-low beta)",
    "CRM": "large-cap technology equity (higher beta)",
    # Universe B (strictly unseen tickers, zero bond ETFs, unbiased seed=42 stocks)
    "IWM": "broad U.S. equity ETF (higher beta)",
    "DIA": "broad U.S. equity ETF (medium-low beta)",
    "SLV": "precious metals commodity ETF (higher volatility)",
    "USO": "energy commodity ETF (cyclical)",
    "GDX": "precious metals producers ETF (defensive/commodity beta)",
    "XLY": "consumer discretionary sector ETF (cyclical)",
    "XLU": "utilities sector ETF (defensive)",
    "XLB": "materials sector ETF (cyclical)",
    "XLC": "communications sector ETF (medium-high beta)",
    "XBI": "healthcare sub-sector ETF (high beta)",
    "KRE": "financials sub-sector ETF (high beta)",
    "XRT": "consumer sub-sector ETF (cyclical)",
    "AFRM": "financials/tech equity (high beta)",
    "ALGN": "healthcare equity (high beta)",
    "BMY": "healthcare equity (low-medium beta)",
    "CB": "financials equity (defensive/low beta)",
    "CF": "materials equity (cyclical)",
    "COIN": "financials equity (very high beta)",
    "EXPE": "consumer cyclical equity (high beta)",
    "GD": "industrials equity (defensive/low beta)",
    "HLT": "consumer cyclical equity (medium beta)",
    "NUE": "materials equity (cyclical)",
    "TMUS": "communications equity (defensive/low beta)",
    "VLO": "energy equity (cyclical)",
}


def _make_prompt_text(
    interval: str,
    objective: str,
    basket: List[str],
    repair_context: str | None = None,
) -> Tuple[str, Dict[str, str]]:
    ticker_map = {f"ASSET_{i+1}": sym for i, sym in enumerate(basket)}
    asset_lines = "\n".join(
        f"- ASSET_{i+1}: {ASSET_ROLES[sym]}" for i, sym in enumerate(basket)
    )
    guide = SDK_SPEC_DAILY if interval == "Day" else SDK_SPEC_MINUTE
    body = (
        f"Task ({interval} bars, evaluation dates & tickers masked):\n"
        f"{objective}\n\n"
        f"Allowed masked assets (use ONLY these symbols):\n{asset_lines}\n"
    )
    if repair_context:
        body += f"\nExisting weak NexusTrade SDK strategy & diagnostics to repair:\n{repair_context}\n"
    body += f"\n{guide}"
    return body, ticker_map


def build_eval_prompts() -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    pid = 0

    def add(
        interval: str,
        universe_split: str,
        archetype: str,
        basket: List[str],
        objective: str,
        repair_context: str | None = None,
    ) -> None:
        nonlocal pid
        pid += 1
        text, tmap = _make_prompt_text(interval, objective, basket, repair_context)
        prompts.append({
            "prompt_id": f"auth_eval_{pid:03d}",
            "interval": interval,
            "universe_split": universe_split,
            "archetype": archetype,
            "basket": basket,
            "ticker_map": tmap,
            "windows": DAILY_EVAL_WINDOWS if interval == "Day" else MINUTE_EVAL_WINDOWS,
            "prompt": text,
        })

    # === 1. 50 DAILY PROMPTS ON STRICTLY UNSEEN UNIVERSE B (ZERO BOND ETFS) ===
    unbiased_stocks = ["AFRM", "ALGN", "BMY", "CB", "CF", "COIN", "EXPE", "GD", "HLT", "NUE", "TMUS", "VLO"]
    objectives_single = [
        "Design a risk-managed trend-following strategy for ASSET_1 that captures sustained uptrends while stepping aside during deep drawdowns. Beat ASSET_1 buy-and-hold on risk-adjusted Sortino while keeping average invested exposure well above 10%.",
        "Design an adaptive momentum + volatility-guarded strategy for ASSET_1 that avoids whipsaw in choppy periods while staying invested during strong rallies.",
        "Design a disciplined swing strategy for ASSET_1 combining trend confirmation with oversold entry timing and protective risk management.",
        "Design a regime-aware trading system for ASSET_1 that cuts downside tail risk during selloffs while participating in recoveries.",
    ]
    for i, sym in enumerate(unbiased_stocks):
        add("Day", "universe_b_unseen", "single_stock_unbiased", [sym], objectives_single[i % len(objectives_single)])
    for i, sym in enumerate(["IWM", "DIA", "USO", "SLV"]):
        add("Day", "universe_b_unseen", "single_etf_unseen", [sym], objectives_single[i % len(objectives_single)])

    baskets_b_multi = [
        (["IWM", "XLU"], "Design a tactical risk-on/risk-off rotation strategy between higher-beta equity ASSET_1 and defensive sector ASSET_2 based on trend and momentum."),
        (["IWM", "GDX"], "Design a trend-filtered strategy on ASSET_1 that rotates into uncorrelated commodity-hedge ASSET_2 during equity downtrends."),
        (["DIA", "XLU", "SLV"], "Design a 3-asset all-weather rotation strategy balancing equity ASSET_1, defensive sector ASSET_2, and precious metals ASSET_3 across bull and shock regimes."),
        (["XLY", "XLU"], "Design a cyclical-vs-defensive sector rotation strategy shifting between ASSET_1 and ASSET_2 using relative momentum and trend."),
        (["XLY", "XLU", "GDX"], "Design a 3-asset defensive rotation strategy that favors ASSET_1 in uptrends, rotates to ASSET_2 in chop, and uses ASSET_3 in risk-off shocks."),
        (["XLB", "XLC", "XLU"], "Design a cross-sector rotation strategy across materials ASSET_1, communications ASSET_2, and defensive buffer ASSET_3."),
        (["KRE", "XLU"], "Design a cyclical financials-vs-defensive utilities rotation strategy between ASSET_1 and ASSET_2."),
        (["XBI", "GDX", "SLV"], "Design a high-beta equity vs. precious-metals defensive allocation strategy across ASSET_1, ASSET_2, and ASSET_3."),
        (["IWM", "XLU", "GDX", "SLV"], "Design a 4-asset tactical portfolio across broad equities, defensive utilities, and precious metals that maximizes cross-regime Sortino."),
        (["DIA", "XLC", "XRT", "XLU"], "Design a 4-asset sector tactical allocation strategy that reduces drawdowns during equity shocks while keeping upside."),
        (["USO", "GDX", "DIA"], "Design a commodity-plus-equity tactical rotation strategy across ASSET_1, ASSET_2, and ASSET_3."),
        (["XLY", "XLB", "XLU", "SLV"], "Design a 4-asset sector-plus-metals dynamic allocation strategy targeting strong risk-adjusted alpha over equal-weight buy-and-hold."),
        (["TMUS", "BMY", "GDX"], "Design a defensive equity + metals portfolio across ASSET_1, ASSET_2, and ASSET_3 with disciplined trend filters."),
        (["GD", "CB", "SLV"], "Design a defensive equity strategy on ASSET_1 and ASSET_2 with commodity-hedge ASSET_3 rotation during drawdowns."),
        (["NUE", "CF", "VLO", "XLU"], "Design a cyclical equity rotation strategy across ASSET_1, ASSET_2, ASSET_3 with defensive sector safety valve ASSET_4."),
        (["AFRM", "COIN", "XLU"], "Design a strict volatility-controlled momentum strategy for high-beta ASSET_1 and ASSET_2 that protects capital in defensive ASSET_3 when trends break."),
        (["EXPE", "HLT", "XLU"], "Design a cyclical growth strategy on ASSET_1 and ASSET_2 that rotates into defensive ASSET_3 during risk-off selloffs."),
        (["ALGN", "BMY", "CB", "GDX"], "Design a diversified 4-asset portfolio across equities and precious metals that cuts laggard exposure quickly."),
    ]
    for basket, obj in baskets_b_multi:
        add("Day", "universe_b_unseen", "multi_asset_unseen", basket, obj)

    weak_whipsaw = (
        "```python\n"
        "import nexustrade as nt\n"
        "book = nt.portfolio('Hyperactive SMA3', [\n"
        "    nt.strategy('Buy', nt.Price('ASSET_1') > nt.SMA('ASSET_1', 3), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "    nt.strategy('Sell', nt.Price('ASSET_1') < nt.SMA('ASSET_1', 3), nt.sell(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of position')),\n"
        "], initial_value=10000)\n"
        "```"
    )
    weak_overfit_cash = (
        "```python\n"
        "import nexustrade as nt\n"
        "book = nt.portfolio('Rare RSI18', [\n"
        "    nt.strategy('Buy', nt.RSI('ASSET_1', 14) < nt.Value(18), nt.buy(nt.stock_asset('ASSET_1'), 15, allocation_type='percent of buying power')),\n"
        "], initial_value=10000)\n"
        "```"
    )
    weak_unhedged_highbeta = (
        "```python\n"
        "import nexustrade as nt\n"
        "book = nt.portfolio('Unhedged Hold', [\n"
        "    nt.strategy('Buy', nt.PositionValue('ASSET_1') <= nt.Value(0), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "], initial_value=10000)\n"
        "```"
    )
    repair_cases_b = [
        (["IWM", "XLU"], weak_whipsaw, "Diagnosis: 3-day SMA triggers constant whipsaw and slippage drag, with no defensive rotation during selloffs. Repair into a slower, cleaner regime-rotation strategy using ASSET_1 and ASSET_2."),
        (["XLY", "XLU"], weak_whipsaw, "Diagnosis: 3-day SMA overtrades noise and misses sustained sector trends. Repair into a clean sector-rotation strategy between ASSET_1 and ASSET_2."),
        (["DIA", "GDX"], weak_overfit_cash, "Diagnosis: RSI < 18 almost never triggers and 15% sizing leaves >90% idle cash. Repair into an actively deployed, risk-managed strategy using ASSET_1 and ASSET_2."),
        (["XLC", "XLU"], weak_overfit_cash, "Diagnosis: Overly restrictive RSI threshold keeps capital idle through entire bull trends. Repair into a disciplined trend + defensive allocation strategy."),
        (["COIN", "XLU"], weak_unhedged_highbeta, "Diagnosis: Unhedged 100% buy-and-hold suffers extreme >50% drawdowns on very high-beta ASSET_1. Repair by adding trend/volatility exit protection into defensive ASSET_2."),
        (["AFRM", "GDX"], weak_unhedged_highbeta, "Diagnosis: Static buy-and-hold endures severe bear drawdowns. Repair with clear trend-following and defensive rotation into ASSET_2."),
        (["ALGN", "XLU"], weak_unhedged_highbeta, "Diagnosis: Unconditional buy-and-hold bleeds through prolonged multi-quarter downtrends. Repair with trend protection and cooldown discipline."),
        (["VLO", "XLU"], weak_whipsaw, "Diagnosis: Ultra-short 3-day SMA gets chopped up in energy cycles. Repair with intermediate trend/momentum rules and defensive rotation to ASSET_2."),
        (["NUE", "GDX"], weak_unhedged_highbeta, "Diagnosis: Unmanaged cyclical equity drawdown crushes Sortino. Repair using trend confirmation and defensive hedge ASSET_2."),
        (["CF", "XLU"], weak_whipsaw, "Diagnosis: Fast 3-day SMA causes excessive turnover on a cyclical stock. Repair with slower trend filter and protective exits into ASSET_2."),
        (["BMY", "XLU"], weak_unhedged_highbeta, "Diagnosis: Holding ASSET_1 unconditionally drags portfolio during prolonged underperformance. Repair with relative strength rotation between ASSET_1 and ASSET_2."),
        (["EXPE", "GDX"], weak_overfit_cash, "Diagnosis: Tiny 15% allocation and extreme RSI < 18 miss almost all rallies. Repair into a full-capital risk-managed strategy."),
        (["SLV", "XLU"], weak_whipsaw, "Diagnosis: 3-day SMA whipsaws violently on precious-metals volatility. Repair into a smoother momentum/volatility-managed strategy with ASSET_2 defensive ballast."),
        (["KRE", "XLU"], weak_overfit_cash, "Diagnosis: Extreme RSI threshold never fires reliably. Repair into a realistic cyclical-vs-defensive sector rotation strategy."),
        (["XLB", "XLU", "GDX"], weak_whipsaw, "Diagnosis: Fast 3-day single-asset rule ignores defensive alternatives ASSET_2 and ASSET_3. Repair into a calm weekly-checked 3-asset rotation portfolio."),
        (["IWM", "DIA", "GDX"], weak_overfit_cash, "Diagnosis: Strategy sits in cash and ignores ASSET_2 and ASSET_3. Repair into a diversified equity-plus-metals tactical rotation portfolio."),
    ]
    for basket, parent_sdk, diag in repair_cases_b:
        add("Day", "universe_b_unseen", "repair_unseen", basket, "Repair the flawed NexusTrade SDK strategy below so it achieves strong, stable cross-regime risk-adjusted performance.", f"Parent SDK Strategy:\n{parent_sdk}\n{diag}")

    # === 2. 25 DAILY PROMPTS ON UNIVERSE A (SEEN TICKERS, UNSEEN E1/E2/E3 WINDOWS, MASKED) ===
    baskets_a_daily = [
        (["SPY"], "Design a risk-managed trend strategy on ASSET_1 that reduces drawdown in shocks while staying mostly invested in bull phases."),
        (["QQQ"], "Design a momentum + drawdown-control strategy on ASSET_1 that avoids deep tech crashes while capturing recoveries."),
        (["SPY", "GLD"], "Design a classic equity/gold tactical rotation strategy between ASSET_1 and ASSET_2."),
        (["QQQ", "GLD"], "Design a growth-equity vs. gold defensive rotation strategy across ASSET_1 and ASSET_2."),
        (["SPY", "XLP", "GLD"], "Design a 3-asset macro rotation portfolio across equities ASSET_1, defensive staples ASSET_2, and gold ASSET_3."),
        (["XLK", "XLP"], "Design a cyclical tech vs. defensive consumer staples sector rotation strategy."),
        (["XLF", "XLV", "GLD"], "Design a 3-asset tactical portfolio rotating across financials ASSET_1, healthcare ASSET_2, and gold ASSET_3."),
        (["XLE", "XLK", "GLD"], "Design an energy + tech + gold tactical allocation strategy resilient to both inflation shocks and growth slowdowns."),
        (["XLI", "XLP", "GLD"], "Design an industrials/staples/gold risk-managed strategy that cuts cyclical exposure in drawdowns."),
        (["SPY", "QQQ", "XLP", "GLD"], "Design a 4-asset core macro portfolio targeting high cross-regime Sortino and low drawdown."),
        (["AAPL", "GLD"], "Design a trend-filtered strategy on ASSET_1 that rotates into defensive ASSET_2 during sustained downturns."),
        (["MSFT", "XLP"], "Design a momentum + defensive-staples rotation strategy across ASSET_1 and ASSET_2."),
        (["NVDA", "GLD"], "Design a strict volatility- and trend-managed strategy for high-beta ASSET_1 with defensive ASSET_2 fallback."),
        (["AMZN", "XLP"], "Design a growth-vs-staples rotation strategy between ASSET_1 and ASSET_2."),
        (["GOOGL", "GLD"], "Design a trend-following strategy on ASSET_1 with gold defensive ballast ASSET_2."),
        (["JPM", "XOM", "GLD"], "Design a cyclical financials-and-energy rotation portfolio with defensive metals protection ASSET_3."),
        (["WMT", "JNJ", "PG"], "Design a 3-stock defensive equity portfolio using trend and relative momentum rebalancing."),
        (["AVGO", "CRM", "XLP"], "Design a tech equity pair strategy with defensive staples protection during tech selloffs."),
        (["HD", "COST", "XLP"], "Design a retail & staples tactical allocation portfolio across ASSET_1, ASSET_2, and ASSET_3."),
        (["SMH", "XLF", "XLE", "XLV"], "Design a 4-sector equal-opportunity momentum rotation strategy across ASSET_1..ASSET_4."),
    ]
    for basket, obj in baskets_a_daily:
        add("Day", "universe_a_unseen_time", "daily_univ_a", basket, obj)

    repair_cases_a = [
        (["SPY", "GLD"], weak_whipsaw, "Diagnosis: 3-day SMA overtrades noise on ASSET_1. Repair into a calm multi-week trend rotation between ASSET_1 and ASSET_2."),
        (["QQQ", "XLP"], weak_overfit_cash, "Diagnosis: RSI < 18 and 15% sizing keep portfolio mostly in cash. Repair into an actively deployed momentum/defensive rotation."),
        (["XLE", "XLP"], weak_unhedged_highbeta, "Diagnosis: Unhedged energy equity suffers large drawdowns. Repair with cyclical-to-defensive rotation into ASSET_2."),
        (["NVDA", "GLD"], weak_unhedged_highbeta, "Diagnosis: Unconditional single-stock hold has huge drawdown swings. Repair with trend protection and gold fallback ASSET_2."),
        (["SMH", "XLF", "GLD"], weak_whipsaw, "Diagnosis: 3-day SMA ignores ASSET_2 and ASSET_3 and incurs whipsaw. Repair into a weekly-evaluated 3-asset tactical portfolio."),
    ]
    for basket, parent_sdk, diag in repair_cases_a:
        add("Day", "universe_a_unseen_time", "repair_univ_a", basket, "Repair the flawed NexusTrade SDK strategy below for stronger multi-regime risk-adjusted performance.", f"Parent SDK Strategy:\n{parent_sdk}\n{diag}")

    # === 3. 15 MINUTE PROMPTS ON STRICTLY UNSEEN ULTRA-DENSE Q5 MINUTE EVAL B ETFS ===
    min_obj_single = [
        "Design an intraday 1-minute VWAP trend-continuation strategy for ASSET_1 that waits past opening volatility (MinutesAfterOpen >= 15), trades clean trend alignment, and manages risk before close.",
        "Design an intraday 1-minute opening-range / EMA-momentum strategy for ASSET_1 using session timing (MinutesAfterOpen, MinutesUntilClose) to avoid choppy open/close noise.",
        "Design an intraday 1-minute RSI + VWAP pullback strategy for ASSET_1 with disciplined exit rules and cooldowns (MinutesSinceOrder) to avoid overtrading slippage.",
    ]
    for i, sym in enumerate(["IWM", "GDX", "KRE", "XLU", "XBI", "XLY"]):
        add("Minute", "minute_b_unseen", "minute_single_unseen", [sym], min_obj_single[i % len(min_obj_single)])
        add("Minute", "minute_b_unseen", "minute_single_unseen_alt", [sym], min_obj_single[(i + 1) % len(min_obj_single)])
    min_baskets_b = [
        (["IWM", "XLU"], "Design a 1-minute intraday risk-on/defensive rotation strategy between broad equity ASSET_1 and defensive utilities ASSET_2 using VWAP and intraday momentum."),
        (["XBI", "GDX"], "Design a 1-minute intraday high-beta vs. precious-metals rotation strategy across ASSET_1 and ASSET_2 with MinutesSinceOrder cooldowns."),
        (["KRE", "XLY"], "Design a 1-minute intraday cyclical sector rotation strategy across ASSET_1 and ASSET_2 with session-clock gating."),
    ]
    for basket, obj in min_baskets_b:
        add("Minute", "minute_b_unseen", "minute_multi_unseen", basket, obj)

    # === 4. 10 MINUTE PROMPTS ON ULTRA-DENSE Q5 MINUTE TRAIN A ETFS (UNSEEN M_E1/M_E2/M_E3 WINDOWS) ===
    for i, sym in enumerate(["SPY", "QQQ", "SMH", "XLE", "XLK", "XLF"]):
        add("Minute", "minute_a_unseen_time", "minute_single_a", [sym], min_obj_single[i % len(min_obj_single)])
    min_baskets_a = [
        (["SPY", "XLE"], "Design a 1-minute intraday broad-equity vs. energy rotation strategy using VWAP, EMA trend, and MinutesSinceOrder cooldowns."),
        (["QQQ", "XLF"], "Design a 1-minute intraday growth/financials tactical strategy that cuts whipsaw during sudden intraday selloffs."),
        (["SMH", "XLK"], "Design a 1-minute intraday tech momentum rotation strategy with session-clock filters."),
        (["SPY", "QQQ", "XLE"], "Design a 3-asset 1-minute intraday tactical strategy across ASSET_1, ASSET_2, and ASSET_3."),
    ]
    for basket, obj in min_baskets_a:
        add("Minute", "minute_a_unseen_time", "minute_multi_a", basket, obj)

    assert len(prompts) == 100, f"Expected 100 prompts, got {len(prompts)}"
    return prompts


def make_same_basket_bh_spec(n_assets: int) -> Dict[str, Any]:
    w = round(1.0 / n_assets, 6)
    allocs = [{"symbol": f"ASSET_{i+1}", "weight": w} for i in range(n_assets)]
    if sum(a["weight"] for a in allocs) > 1.0:
        allocs[-1]["weight"] = round(1.0 - sum(a["weight"] for a in allocs[:-1]), 6)
    return {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Same-Basket Equal-Weight Buy & Hold",
                "action": {"type": "Rebalance", "allocations": allocs},
                "condition": {
                    "type": "Base",
                    "lhs": {"type": "DaysSinceStrategyFired"},
                    "comparison": "greaterThan",
                    "rhs": {"type": "Value", "value": 9000},
                },
            }
        ],
    }


def make_random_valid_strategy(rng: random.Random, n_assets: int, interval: str) -> Dict[str, Any]:
    sym = f"ASSET_{rng.randint(1, n_assets)}"
    if interval == "Day":
        ind_choice = rng.choice(["SMA", "EMA", "RSI", "ROC"])
        if ind_choice in ("SMA", "EMA"):
            itype = "SimpleMovingAverage" if ind_choice == "SMA" else "ExponentialMovingAverage"
            win = rng.choice([10, 20, 50, 100])
            entry_cond = {"type": "Base", "lhs": {"type": "Price", "targetAsset": {"symbol": sym}}, "comparison": "greaterThan", "rhs": {"type": itype, "targetAsset": {"symbol": sym}, "window": {"length": win}}}
            exit_cond = {"type": "Base", "lhs": {"type": "Price", "targetAsset": {"symbol": sym}}, "comparison": "lessThan", "rhs": {"type": itype, "targetAsset": {"symbol": sym}, "window": {"length": win}}}
        elif ind_choice == "RSI":
            win = rng.choice([7, 14, 21])
            lo = rng.choice([30, 35, 40, 45])
            hi = rng.choice([60, 65, 70, 75])
            entry_cond = {"type": "Base", "lhs": {"type": "RelativeStrengthIndex", "targetAsset": {"symbol": sym}, "window": {"length": win}}, "comparison": "lessThan", "rhs": {"type": "Value", "value": lo}}
            exit_cond = {"type": "Base", "lhs": {"type": "RelativeStrengthIndex", "targetAsset": {"symbol": sym}, "window": {"length": win}}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": hi}}
        else:
            win = rng.choice([10, 20, 40, 60])
            entry_cond = {"type": "Base", "lhs": {"type": "PriceRateOfChange", "targetAsset": {"symbol": sym}, "window": {"length": win}}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": rng.choice([-2, 0, 2])}}
            exit_cond = {"type": "Base", "lhs": {"type": "PriceRateOfChange", "targetAsset": {"symbol": sym}, "window": {"length": win}}, "comparison": "lessThan", "rhs": {"type": "Value", "value": rng.choice([-5, -2, 0])}}
        return {
            "initialValue": 10000,
            "strategies": [
                {
                    "name": f"Random Buy {sym}",
                    "action": {"type": "Buy", "targetAsset": {"symbol": sym, "type": "Stock"}, "amount": {"type": "percent of buying power", "amount": rng.choice([50, 75, 100])}},
                    "condition": {"type": "And", "conditions": [entry_cond, {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": sym}]}, "comparison": "lessThanOrEqual", "rhs": {"type": "Value", "value": 0}}]},
                },
                {
                    "name": f"Random Sell {sym}",
                    "action": {"type": "Sell", "targetAsset": {"symbol": sym, "type": "Stock"}, "amount": {"type": "percent of position", "amount": 100}},
                    "condition": {"type": "And", "conditions": [exit_cond, {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": sym}]}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": 0}}]},
                },
            ],
        }
    else:
        open_delay = rng.choice([10, 20, 30, 45])
        close_buf = rng.choice([10, 20, 30])
        ind_choice = rng.choice(["VWAP", "EMA", "RSI"])
        if ind_choice == "VWAP":
            entry_sig = {"type": "Base", "lhs": {"type": "Price", "targetAsset": {"symbol": sym}}, "comparison": rng.choice(["greaterThan", "lessThan"]), "rhs": {"type": "VWAP", "targetAsset": {"symbol": sym}}}
        elif ind_choice == "EMA":
            win = rng.choice([15, 30, 60])
            entry_sig = {"type": "Base", "lhs": {"type": "Price", "targetAsset": {"symbol": sym}}, "comparison": "greaterThan", "rhs": {"type": "ExponentialMovingAverage", "targetAsset": {"symbol": sym}, "window": {"length": win}}}
        else:
            entry_sig = {"type": "Base", "lhs": {"type": "RelativeStrengthIndex", "targetAsset": {"symbol": sym}, "window": {"length": 14}}, "comparison": "lessThan", "rhs": {"type": "Value", "value": rng.choice([30, 35, 40])}}
        return {
            "initialValue": 10000,
            "strategies": [
                {
                    "name": f"Random Intraday Buy {sym}",
                    "action": {"type": "Buy", "targetAsset": {"symbol": sym, "type": "Stock"}, "amount": {"type": "percent of buying power", "amount": 100}},
                    "condition": {"type": "And", "conditions": [
                        {"type": "Base", "lhs": {"type": "MinutesAfterOpen"}, "comparison": "greaterThanOrEqual", "rhs": {"type": "Value", "value": open_delay}},
                        {"type": "Base", "lhs": {"type": "MinutesUntilClose"}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": close_buf + 15}},
                        entry_sig,
                        {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": sym}]}, "comparison": "lessThanOrEqual", "rhs": {"type": "Value", "value": 0}},
                    ]},
                },
                {
                    "name": f"Random Intraday Flatten {sym}",
                    "action": {"type": "Sell", "targetAsset": {"symbol": sym, "type": "Stock"}, "amount": {"type": "percent of position", "amount": 100}},
                    "condition": {"type": "And", "conditions": [
                        {"type": "Base", "lhs": {"type": "MinutesUntilClose"}, "comparison": "lessThanOrEqual", "rhs": {"type": "Value", "value": close_buf}},
                        {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": sym}]}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": 0}},
                    ]},
                },
            ],
        }


def bootstrap_ci_95(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def eval_baseline(
    prompts: List[Dict[str, Any]],
    dstore: PriceStore,
    mstore: PriceStore,
    spec_fn,
    *,
    slippage_bps: float = 5.0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    t0 = time.perf_counter()
    scores, sortinos, alphas, dds = [], [], [], []
    by_interval: Dict[str, List[float]] = {"Day": [], "Minute": []}
    for p in prompts:
        store = dstore if p["interval"] == "Day" else mstore
        spec = spec_fn(p)
        mw = run_multi_window_backtest(
            spec,
            store,
            p["windows"],
            ticker_map=p["ticker_map"],
            slippage_bps=slippage_bps,
        )
        scores.append(mw["aggregate_score"])
        sortinos.append(mw["mean_sortino"])
        alphas.append(mw["mean_alpha_pct"])
        dds.append(mw["mean_max_drawdown"])
        by_interval[p["interval"]].append(mw["aggregate_score"])
    elapsed = time.perf_counter() - t0
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "n_prompts": len(prompts),
        "slippage_bps": slippage_bps,
        "elapsed_sec": round(elapsed, 2),
        "mean_aggregate_score": round(float(np.mean(arr)), 4),
        "day_mean_score": round(float(np.mean(by_interval["Day"])), 4),
        "minute_mean_score": round(float(np.mean(by_interval["Minute"])), 4),
        "mean_sortino": round(float(np.mean(sortinos)), 4),
        "mean_alpha_vs_same_basket_pct": round(float(np.mean(alphas)), 4),
        "mean_max_drawdown_pct": round(float(np.mean(dds)), 4),
    }, arr


def main() -> int:
    prompts = build_eval_prompts()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_PROMPTS.open("w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    print(f"Wrote {len(prompts)} prompts -> {OUT_PROMPTS}")
    splits = {}
    for p in prompts:
        splits[p["universe_split"]] = splits.get(p["universe_split"], 0) + 1
    print("Split breakdown:", splits)

    t0 = time.perf_counter()
    dstore = PriceStore.from_parquet(str(DAILY_PARQUET), interval="Day")
    mstore = PriceStore.from_parquet(str(MINUTE_PARQUET), interval="Minute")
    print(f"Loaded Daily + 1-Minute stores in {time.perf_counter()-t0:.2f}s")

    bh_res, bh_scores = eval_baseline(
        prompts, dstore, mstore, lambda p: make_same_basket_bh_spec(len(p["basket"])), slippage_bps=5.0
    )

    # Random Valid-Strategy baseline at 5, 10, 20 bps (3 seeds at 5 bps + sensitivity at 10 & 20 bps)
    rand_runs_5 = []
    rand_score_vecs = []
    for seed in (101, 202, 303):
        rng = random.Random(seed)
        r, vec = eval_baseline(
            prompts, dstore, mstore,
            lambda p, _rng=rng: make_random_valid_strategy(_rng, len(p["basket"]), p["interval"]),
            slippage_bps=5.0,
        )
        rand_runs_5.append(r)
        rand_score_vecs.append(vec)
    mean_rand_vec = np.mean(np.stack(rand_score_vecs, axis=0), axis=0)
    margin_vs_bh = mean_rand_vec - bh_scores
    ci_lo, ci_hi = bootstrap_ci_95(margin_vs_bh)

    slippage_sensitivity = {}
    for bps in (5.0, 10.0, 20.0):
        rng = random.Random(101)
        r_bps, vec_bps = eval_baseline(
            prompts, dstore, mstore,
            lambda p, _rng=rng: make_random_valid_strategy(_rng, len(p["basket"]), p["interval"]),
            slippage_bps=bps,
        )
        slippage_sensitivity[f"{int(bps)}bps"] = {
            "mean_score": r_bps["mean_aggregate_score"],
            "day_score": r_bps["day_mean_score"],
            "minute_score": r_bps["minute_mean_score"],
            "margin_vs_same_basket_bh": round(float(np.mean(vec_bps - bh_scores)), 4),
        }

    summary = {
        "eval_file": str(OUT_PROMPTS),
        "splits": splits,
        "same_basket_buy_and_hold": bh_res,
        "random_valid_strategy_3seed_avg": {
            "seeds": [101, 202, 303],
            "mean_elapsed_sec": round(float(np.mean([r["elapsed_sec"] for r in rand_runs_5])), 2),
            "mean_aggregate_score": round(float(np.mean([r["mean_aggregate_score"] for r in rand_runs_5])), 4),
            "day_mean_score": round(float(np.mean([r["day_mean_score"] for r in rand_runs_5])), 4),
            "minute_mean_score": round(float(np.mean([r["minute_mean_score"] for r in rand_runs_5])), 4),
            "mean_sortino": round(float(np.mean([r["mean_sortino"] for r in rand_runs_5])), 4),
            "mean_alpha_vs_same_basket_pct": round(float(np.mean([r["mean_alpha_vs_same_basket_pct"] for r in rand_runs_5])), 4),
            "margin_vs_same_basket_bh": round(float(np.mean(margin_vs_bh)), 4),
            "margin_vs_same_basket_bh_ci95": [ci_lo, ci_hi],
        },
        "slippage_sensitivity_seed101": slippage_sensitivity,
    }
    OUT_BASELINES.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== 100-PROMPT NON-BOND COARSE-MASKED BASELINES (REAL IEX DATA) ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
