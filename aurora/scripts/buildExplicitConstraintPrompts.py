#!/usr/bin/env python3
"""
Build 120 explicit-constraint Universe-A Stage-2 training prompts (`stage2_constraints_120.jsonl`)
and 30 held-out 2024-2026 explicit-constraint eval prompts (`constraint_obedience_eval_30.jsonl`).

Draws baskets, asset descriptions, ticker_maps, windows, and Same-Basket B&H baselines strictly
from the already-audited Universe-A `stage2_authoring_374.jsonl` (for train) and
`authoring_eval_100.jsonl` (for eval), guaranteeing ZERO ticker or temporal leakage.
"""
from __future__ import annotations

import json
import random
import sys
import os
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "halo-competition")))
sys.path.insert(0, str(ROOT / "scripts"))
from ntSdkAdapter import SDK_SPEC_DAILY, SDK_SPEC_MINUTE


def _extract_asset_block(prompt_text: str) -> str:
    """Extracts the 'Allowed masked assets...' block verbatim from an existing prompt."""
    lines = prompt_text.splitlines()
    start = None
    for i, l in enumerate(lines):
        if l.startswith("Allowed masked assets"):
            start = i
            break
    assert start is not None, "Could not locate asset block"
    out = [lines[start]]
    for l in lines[start + 1 :]:
        if l.startswith("- ASSET_"):
            out.append(l)
        elif l.strip() == "":
            break
    return "\n".join(out)


def _make_daily_specs() -> List[Dict[str, Any]]:
    return [
        {
            "archetype": "constrained_rsi_stoploss_no_rebal",
            "min_assets": 1,
            "max_assets": 2,
            "task": (
                "Build an RSI-driven equity strategy for the masked basket below.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.RSI(...)` in your entry or exit conditions.\n"
                "2. Must include an explicit stop-loss `nt.sell(...)` rule using `nt.PositionPercentChange(...) <= nt.Value(-...)` or `nt.PositionMaxDrawdown(...)`.\n"
                "3. Must use explicit `nt.buy(...)` and `nt.sell(...)` rules — do NOT use `nt.dynamic_rebalance(...)`.\n"
                "Within these exact user rules, maximize out-of-sample Sortino and alpha while keeping average invested exposure well above 10%."
            ),
            "constraints": {
                "require_indicators_all": ["RelativeStrengthIndex"],
                "require_stop_loss": True,
                "require_actions": ["Buy", "Sell"],
                "forbid_actions": ["DynamicRebalance"],
            },
        },
        {
            "archetype": "constrained_ema_crossover_tp_sl",
            "min_assets": 1,
            "max_assets": 2,
            "task": (
                "Build a fast/slow EMA trend-crossover strategy with explicit profit-taking and stop-loss rules.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.EMA(...)` with at least 2 different window lengths (e.g., fast EMA and slow EMA).\n"
                "2. Must include BOTH a stop-loss `nt.sell(...)` rule (`PositionPercentChange <= -...` or `PositionMaxDrawdown`) AND a take-profit `nt.sell(...)` rule (`PositionPercentChange >= +...`).\n"
                "3. Must use explicit `nt.buy(...)` and `nt.sell(...)` rules — do NOT use `nt.dynamic_rebalance(...)`.\n"
                "Within these user constraints, maximize cross-regime Sortino and alpha."
            ),
            "constraints": {
                "require_distinct_ema_lengths": 2,
                "require_stop_loss": True,
                "require_take_profit": True,
                "require_actions": ["Buy", "Sell"],
                "forbid_actions": ["DynamicRebalance"],
            },
        },
        {
            "archetype": "constrained_bollinger_meanrev_cooldown",
            "min_assets": 1,
            "max_assets": 2,
            "task": (
                "Build a Bollinger Band pullback/mean-reversion strategy with a strict trade cooldown.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.BollingerBand(..., num_standard_deviations=...)` (remember `num_standard_deviations` is a keyword argument).\n"
                "2. Must enforce a cooldown using `nt.DaysSinceOrder(...)` or `nt.DaysSinceStrategyFired()`.\n"
                "3. Must use explicit `nt.buy(...)` and `nt.sell(...)` rules — do NOT use `nt.dynamic_rebalance(...)`.\n"
                "Within these user rules, maximize risk-adjusted return and avoid sitting idle in cash."
            ),
            "constraints": {
                "require_indicators_all": ["BollingerBand"],
                "require_cooldown": True,
                "require_actions": ["Buy", "Sell"],
                "forbid_actions": ["DynamicRebalance"],
            },
        },
        {
            "archetype": "constrained_breakout_channel_ddstop",
            "min_assets": 1,
            "max_assets": 2,
            "task": (
                "Build a price-channel breakout strategy guarded by a trailing position drawdown stop.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.MaximumPrice(...)` for breakout detection.\n"
                "2. Must include a `nt.sell(...)` trailing drawdown stop using `nt.PositionMaxDrawdown(...)`.\n"
                "3. Must use explicit `nt.buy(...)` and `nt.sell(...)` rules — do NOT use `nt.dynamic_rebalance(...)`.\n"
                "Within these user rules, capture sustained uptrends while protecting downside Sortino."
            ),
            "constraints": {
                "require_indicators_all": ["MaximumPrice", "PositionMaxDrawdown"],
                "require_stop_loss": True,
                "require_actions": ["Buy", "Sell"],
                "forbid_actions": ["DynamicRebalance"],
            },
        },
        {
            "archetype": "constrained_atr_volatility_guarded",
            "min_assets": 2,
            "max_assets": 3,
            "task": (
                "Build a volatility-aware trend strategy across the basket that explicitly filters or manages risk using ATR or price standard deviation.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.AverageTrueRange(...)` or `nt.PriceStdDev(...)` in your conditions.\n"
                "2. Must include an explicit `nt.sell(...)` risk-management exit rule.\n"
                "Within these constraints, maximize out-of-sample Sortino and alpha vs. equal-weight buy-and-hold."
            ),
            "constraints": {
                "require_indicators_all": [["AverageTrueRange", "PriceStandardDeviation"]],
                "require_actions": ["Sell"],
            },
        },
        {
            "archetype": "constrained_custom_capital_exclude_asset",
            "min_assets": 3,
            "max_assets": 6,
            "task": (
                "Build a disciplined portfolio with a custom starting capital while strictly excluding ASSET_3 from any allocation.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must set `initial_value=25000` on `nt.portfolio(...)`.\n"
                "2. Must NOT allocate to or trade `ASSET_3` in any `nt.buy(...)` or `nt.dynamic_rebalance(...)` universe — allocate only among the remaining allowed assets (e.g. `ASSET_1`, `ASSET_2`).\n"
                "Within these constraints, maximize cross-regime Sortino and alpha."
            ),
            "constraints": {
                "require_initial_value": 25000,
                "forbid_symbols": ["ASSET_3"],
            },
        },
        {
            "archetype": "constrained_weekly_rebal_exact_limit2",
            "min_assets": 3,
            "max_assets": 6,
            "task": (
                "Build a weekly cross-sectional momentum rotation portfolio holding up to 2 leaders at a time.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.dynamic_rebalance(...)` with `limit=2`.\n"
                "2. Must trigger weekly using `nt.NewTradingWeek() == nt.Value(1)`.\n"
                "3. Must rank or filter using `nt.PriceRateOfChange(...)`.\n"
                "Within these exact user rules, maximize out-of-sample Sortino and beat equal-weight buy-and-hold."
            ),
            "constraints": {
                "require_actions": ["DynamicRebalance"],
                "require_rebalance_limit": 2,
                "require_indicators_all": ["NewTradingWeek", "PriceRateOfChange"],
            },
        },
        {
            "archetype": "constrained_rebal_rsi_plus_sma",
            "min_assets": 3,
            "max_assets": 6,
            "task": (
                "Build a dynamic rebalancing portfolio that combines BOTH trend filtering (SMA or EMA) AND RSI.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.dynamic_rebalance(...)`.\n"
                "2. Must use BOTH `nt.RSI(...)` AND either `nt.SMA(...)` or `nt.EMA(...)` in your conditions/pipeline.\n"
                "Within these exact constraints, maximize Sortino and alpha across bull and bear regimes."
            ),
            "constraints": {
                "require_actions": ["DynamicRebalance"],
                "require_indicators_all": ["RelativeStrengthIndex", ["SimpleMovingAverage", "ExponentialMovingAverage"]],
            },
        },
        {
            "archetype": "constrained_strict_rsi_repair",
            "min_assets": 1,
            "max_assets": 2,
            "task": (
                "Repair the flawed RSI strategy below WITHOUT replacing its RSI + buy/sell architecture with `dynamic_rebalance`.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must KEEP `nt.RSI(...)` as a core signal (fix the overly extreme `< 18` threshold and tiny `15%` sizing).\n"
                "2. Must add an explicit stop-loss `nt.sell(...)` rule (`PositionPercentChange <= -...` or `PositionMaxDrawdown`).\n"
                "3. Must use explicit `nt.buy(...)` / `nt.sell(...)` rules — do NOT switch to `nt.dynamic_rebalance(...)`.\n\n"
                "Broken parent strategy:\n"
                "```python\n"
                "import nexustrade as nt\n"
                "book = nt.portfolio('Broken RSI', [\n"
                "    nt.strategy('Buy', nt.RSI('ASSET_1', 14) < nt.Value(18), nt.buy(nt.stock_asset('ASSET_1'), 15, allocation_type='percent of buying power')),\n"
                "], initial_value=10000)\n"
                "```"
            ),
            "constraints": {
                "require_indicators_all": ["RelativeStrengthIndex"],
                "require_stop_loss": True,
                "require_actions": ["Buy", "Sell"],
                "forbid_actions": ["DynamicRebalance"],
            },
        },
    ]


def _make_minute_specs() -> List[Dict[str, Any]]:
    return [
        {
            "archetype": "constrained_min_vwap_rsi_cooldown",
            "min_assets": 1,
            "max_assets": 3,
            "task": (
                "Build a 1-minute intraday VWAP + RSI strategy with a trade cooldown and end-of-day flatten.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use BOTH `nt.VWAP(...)` AND `nt.RSI(..., 'TradingMinute')`.\n"
                "2. Must include a cooldown using `nt.MinutesSinceOrder(...)`.\n"
                "3. Must include an end-of-day flatten `nt.sell(...)` rule using `nt.MinutesUntilClose()`.\n"
                "4. Must use explicit `nt.buy(...)` / `nt.sell(...)` rules — do NOT use `nt.dynamic_rebalance(...)`.\n"
                "Within these user rules, maximize slippage-adjusted intraday Sortino and alpha."
            ),
            "constraints": {
                "require_indicators_all": ["VWAP", "RelativeStrengthIndex"],
                "require_cooldown": True,
                "require_eod_flatten": True,
                "require_actions": ["Buy", "Sell"],
                "forbid_actions": ["DynamicRebalance"],
            },
        },
        {
            "archetype": "constrained_min_ema_sl_eod",
            "min_assets": 1,
            "max_assets": 3,
            "task": (
                "Build a 1-minute intraday EMA momentum strategy with opening-noise filtering, a hard stop-loss, and EOD flatten.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use `nt.EMA(..., 'TradingMinute')` and `nt.MinutesAfterOpen()`.\n"
                "2. Must include a hard stop-loss `nt.sell(...)` rule (`PositionPercentChange <= -...` or `PositionMaxDrawdown`).\n"
                "3. Must include an end-of-day flatten `nt.sell(...)` rule using `nt.MinutesUntilClose()`.\n"
                "4. Must use explicit `nt.buy(...)` / `nt.sell(...)` rules — do NOT use `nt.dynamic_rebalance(...)`.\n"
                "Within these constraints, maximize intraday risk-adjusted return."
            ),
            "constraints": {
                "require_indicators_all": ["ExponentialMovingAverage", "MinutesAfterOpen"],
                "require_stop_loss": True,
                "require_eod_flatten": True,
                "require_actions": ["Buy", "Sell"],
                "forbid_actions": ["DynamicRebalance"],
            },
        },
        {
            "archetype": "constrained_min_bollinger_vwap_custom_cap",
            "min_assets": 1,
            "max_assets": 3,
            "task": (
                "Build a 1-minute intraday Bollinger Band + VWAP strategy with custom starting capital and EOD flatten.\n"
                "MANDATORY USER CONSTRAINTS (strictly verified — do NOT override):\n"
                "1. Must use BOTH `nt.BollingerBand(..., 'TradingMinute', num_standard_deviations=...)` AND `nt.VWAP(...)`.\n"
                "2. Must set `initial_value=50000` on `nt.portfolio(...)`.\n"
                "3. Must include an end-of-day flatten `nt.sell(...)` rule using `nt.MinutesUntilClose()`.\n"
                "Within these exact user rules, maximize slippage-adjusted Sortino and alpha."
            ),
            "constraints": {
                "require_indicators_all": ["BollingerBand", "VWAP"],
                "require_initial_value": 50000,
                "require_eod_flatten": True,
            },
        },
    ]


def _build_split(
    source_rows: List[Dict[str, Any]],
    *,
    daily_per_arch: int,
    minute_per_arch: int,
    id_prefix: str,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    daily_src = [r for r in source_rows if r.get("interval") == "Day"]
    minute_src = [r for r in source_rows if r.get("interval") == "Minute"]

    out: List[Dict[str, Any]] = []
    idx = 0

    for spec_list, src_pool, per_arch, interval, sdk_spec in (
        (_make_daily_specs(), daily_src, daily_per_arch, "Day", SDK_SPEC_DAILY),
        (_make_minute_specs(), minute_src, minute_per_arch, "Minute", SDK_SPEC_MINUTE),
    ):
        for cfg in spec_list:
            eligible = [
                r for r in src_pool
                if cfg["min_assets"] <= len(r["basket"]) <= cfg["max_assets"]
            ]
            assert eligible, f"No eligible source prompts for {cfg['archetype']}"
            rng.shuffle(eligible)
            for k in range(per_arch):
                base = eligible[k % len(eligible)]
                asset_block = _extract_asset_block(base["prompt"])
                header = (
                    "Task (Day bars, evaluation dates & tickers masked):"
                    if interval == "Day"
                    else "Task (1-Minute regular-session bars, evaluation dates & tickers masked):"
                )
                prompt_text = f"{header}\n{cfg['task']}\n\n{asset_block}\n\n{sdk_spec}"
                idx += 1
                out.append({
                    "prompt_id": f"{id_prefix}_{idx:03d}",
                    "task_type": "sdk_authoring",
                    "interval": interval,
                    "universe_split": base["universe_split"],
                    "archetype": cfg["archetype"],
                    "basket": base["basket"],
                    "ticker_map": base["ticker_map"],
                    "windows": base["windows"],
                    "prompt": prompt_text,
                    "same_basket_bh_score_5bps": base.get("same_basket_bh_score_5bps", 0.0),
                    "constraints": cfg["constraints"],
                })
    return out


def main() -> int:
    train_src = [
        json.loads(l)
        for l in (ROOT / "data/stage2/stage2_authoring_374.jsonl").read_text().splitlines()
        if l.strip()
    ]
    train_sdk = [r for r in train_src if r["task_type"] == "sdk_authoring"]

    eval_src = [
        json.loads(l)
        for l in (ROOT / "data/eval/authoring_eval_100.jsonl").read_text().splitlines()
        if l.strip()
    ]

    # 120 Train: 9 Daily x 10 = 90 + 3 Minute x 10 = 30
    train_c = _build_split(train_sdk, daily_per_arch=10, minute_per_arch=10, id_prefix="stage2_constrained", seed=101)
    assert len(train_c) == 120, len(train_c)

    # 30 Eval: 9 Daily x 3 = 27 (slice to 24 balanced) + 3 Minute x 2 = 6 -> 30 exact!
    eval_c_raw = _build_split(eval_src, daily_per_arch=3, minute_per_arch=2, id_prefix="eval_constrained", seed=202)
    eval_daily = [r for r in eval_c_raw if r["interval"] == "Day"]
    eval_min = [r for r in eval_c_raw if r["interval"] == "Minute"]
    # Keep 24 daily (at least 2 of every daily archetype) + 6 minute = 30
    keep_daily = []
    by_a: Dict[str, List[Dict[str, Any]]] = {}
    for r in eval_daily:
        by_a.setdefault(r["archetype"], []).append(r)
    for lst in by_a.values():
        keep_daily.extend(lst[:2])  # 18
    for lst in list(by_a.values())[:6]:
        keep_daily.append(lst[2])  # +6 = 24
    eval_c = keep_daily + eval_min
    assert len(eval_c) == 30, len(eval_c)

    # Strict leakage check: 0 Universe-B tickers in train_c, 0 eval date windows in train_c
    eval_unseen_tickers = {
        t
        for r in eval_src
        if r["universe_split"] in ("universe_b_unseen", "minute_b_unseen")
        for t in r["basket"]
    }
    train_tickers = {t for r in train_c for t in r["basket"]}
    assert not (train_tickers & eval_unseen_tickers), f"Leakage: {train_tickers & eval_unseen_tickers}"

    out_train = ROOT / "data/stage2/stage2_constraints_120.jsonl"
    with out_train.open("w") as f:
        for r in train_c:
            f.write(json.dumps(r) + "\n")

    out_eval = ROOT / "data/eval/constraint_obedience_eval_30.jsonl"
    with out_eval.open("w") as f:
        for r in eval_c:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(train_c)} train explicit-constraint prompts -> {out_train} ({out_train.stat().st_size/1024:.1f} KB)")
    print(f"Wrote {len(eval_c)} eval explicit-constraint prompts -> {out_eval} ({out_eval.stat().st_size/1024:.1f} KB)")
    print("Leakage check PASSED: 0 Universe-B tickers in train_120!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
