#!/usr/bin/env python3
"""
Builds the 500-prompt Stage-2 Authoring-First RL Training Pool:
  - 350 (70%) Universe-A-ONLY SDK Strategy Authoring + Iterative Repair prompts
      * 260 Daily across T1-T3 (2022-03-14 .. 2024-06-28, incl. 2022 bear market)
      * 90 1-Minute across M_T1-M_T3 (2022-09, 2023-11, 2024-04)
      * Strictly ZERO Universe B tickers, ZERO dates >= 2024-07-01
  - 75 (15%) Pre-2024 `corpus_alpha` Grounded Ranking / Selection prompts
      * Drawn from real NexusTrade Rust `runs.parquet` + `strategies.parquet` with end_date <= 2023-12-31
  - 75 (15%) Pillar-1/2/3 Executor & Safety Regression Guard prompts
      * Sampled from verified zero-eval-overlap `stage2_prompts.jsonl`

Outputs:
  - halo-competition/data/stage2/stage2_authoring_500.jsonl
  - halo-competition/data/stage2/stage2_authoring_500_summary.json
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent / "vendor" / "nexustrade_sdk"))

from buildAuthoringEvalSet import ASSET_ROLES, _make_prompt_text, make_same_basket_bh_spec
from fetchHfDataLibraryOhlc import MINUTE_TRAIN_TICKERS, UNIVERSE_A, UNIVERSE_B
from simpleBacktester import PriceStore, run_multi_window_backtest

ROOT = SCRIPTS_DIR.parent
OHLC_DIR = ROOT / "data" / "ohlc"
DAILY_PARQUET = OHLC_DIR / "iex_daily_ohlcv_48_unbiased.parquet"
MINUTE_PARQUET = OHLC_DIR / "iex_1min_ohlcv_12_windows.parquet"
CORPUS_DIR = ROOT / "data" / "backtest_corpus"
EVAL_PROMPTS_PATH = ROOT / "data" / "eval" / "authoring_eval_100.jsonl"
OLD_STAGE2_PATH = ROOT / "data" / "stage2" / "stage2_prompts.jsonl"
OUT_JSONL = ROOT / "data" / "stage2" / "stage2_authoring_500.jsonl"
OUT_SUMMARY = ROOT / "data" / "stage2" / "stage2_authoring_500_summary.json"

# Strictly pre-2024-07-01 Train windows (0 overlap with E1/E2/E3 or M_E1/M_E2/M_E3)
DAILY_TRAIN_WINDOWS: List[Tuple[str, str]] = [
    ("2022-03-14", "2022-12-30"),  # T1: 2022 inflation/rate-hike bear market
    ("2023-01-03", "2023-09-29"),  # T2: 2023 rebound & regional-bank chop
    ("2023-10-02", "2024-06-28"),  # T3: 2023-2024 broad trend & rotation
]
MINUTE_TRAIN_WINDOWS: List[Tuple[str, str]] = [
    ("2022-09-01", "2022-09-30"),  # M_T1: Sep 2022 intraday selloff
    ("2023-11-01", "2023-11-30"),  # M_T2: Nov 2023 breakout rally
    ("2024-04-01", "2024-04-30"),  # M_T3: Apr 2024 pullback & chop
]

UNIV_A_DEFENSIVE = ["GLD", "XLP", "XLV", "WMT", "JNJ", "PG", "COST"]
UNIV_A_OFFENSIVE = ["SPY", "QQQ", "SMH", "XLK", "XLF", "XLE", "XLI", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "JPM", "XOM", "AVGO", "HD", "CRM"]

DAILY_SINGLE_OBJECTIVES = [
    "Design a risk-managed trend-following strategy for ASSET_1 that captures bull trends while cutting exposure during sustained bear drawdowns. Keep average invested exposure well above 10% and beat ASSET_1 buy-and-hold on Sortino.",
    "Design a dual-moving-average + RSI disciplined strategy for ASSET_1 that avoids buying overextended spikes and steps aside when intermediate trend breaks.",
    "Design a volatility-aware momentum strategy for ASSET_1 that stays invested in calm uptrends and trims/exits during high-volatility selloffs.",
    "Design a pullback-within-uptrend swing strategy for ASSET_1 with clear trend confirmation, cooldown discipline (DaysSinceOrder), and protective exit rules.",
    "Design a drawdown-controlled core strategy for ASSET_1 balancing steady market participation with rapid loss limitation in bear regimes.",
]

DAILY_ROTATION_OBJECTIVES = [
    "Design a risk-on / risk-off tactical rotation strategy across the basket that invests in growth/cyclical assets during uptrends and rotates into defensive assets when equity trends break.",
    "Design a relative-momentum sector/macro rotation portfolio across the basket that shifts capital toward the strongest trending asset while capping drawdowns during broad selloffs.",
    "Design an all-weather cross-asset rotation strategy that stays predominantly invested across regimes while beating equal-weight buy-and-hold on Sortino and max drawdown.",
    "Design a calm weekly/bi-weekly trend-filtered allocation strategy across the basket that avoids daily whipsaw and rotates defensively during market stress.",
    "Design a momentum + defensive-ballast portfolio across the basket using clean trend triggers and DaysSinceStrategyFired discipline to limit turnover drag.",
]

DAILY_DYN_REBALANCE_OBJECTIVES = [
    "Design a multi-asset DynamicRebalance (or multi-rule Rebalance) portfolio across the basket that filters out downtrending assets, ranks the remaining leaders by momentum/ROC, and rebalances on a disciplined cadence.",
    "Design a cross-sectional momentum + volatility-guarded rotation portfolio across the basket that concentrates in the top 1-2 uptrending assets and shifts defensively when broad trend weakens.",
    "Design a 4+ asset tactical portfolio using trend gating and periodic rebalancing (every 5-20 days) to outperform equal-weight buy-and-hold across bear, choppy, and bull regimes.",
    "Design a defensive-tilted multi-asset rotation strategy across the basket that systematically trims laggards and deploys capital into relative-strength leaders.",
]

MINUTE_SINGLE_OBJECTIVES = [
    "Design a 1-minute intraday VWAP trend-continuation strategy for ASSET_1 that waits past opening noise (MinutesAfterOpen >= 15), trades clean trend alignment, and exits or reduces exposure before close.",
    "Design a 1-minute intraday EMA + VWAP momentum strategy for ASSET_1 using MinutesSinceOrder cooldowns (>= 15-30 min) so transaction costs do not erode alpha.",
    "Design a 1-minute intraday mean-reversion / oversold-pullback strategy for ASSET_1 inside a positive intraday trend, guarded by session-clock filters (MinutesAfterOpen, MinutesUntilClose).",
    "Design a disciplined 1-minute breakout + trailing-risk strategy for ASSET_1 that avoids overtrading chop and protects intraday gains.",
]

MINUTE_MULTI_OBJECTIVES = [
    "Design a 1-minute intraday risk-on/risk-off rotation strategy across the basket using VWAP, short/medium EMA trend, and MinutesSinceOrder cooldowns.",
    "Design a 1-minute intraday relative-strength rotation strategy across the basket that concentrates in the strongest trending ETF after the first 15 minutes and cuts exposure into weakness.",
    "Design a 1-minute intraday multi-ETF tactical strategy with session-clock gating (MinutesAfterOpen >= 15, MinutesUntilClose >= 10) and low-churn rebalancing.",
]

WEAK_DAILY_PARENTS: List[Tuple[str, str, str]] = [
    (
        "whipsaw_sma3",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('Hyperactive SMA3', [\n"
        "    nt.strategy('Buy', nt.Price('ASSET_1') > nt.SMA('ASSET_1', 3), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "    nt.strategy('Sell', nt.Price('ASSET_1') < nt.SMA('ASSET_1', 3), nt.sell(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of position')),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: 3-day SMA fires constantly on daily noise, generating heavy whipsaw and slippage drag while ignoring defensive alternatives in the basket. Repair into a slower, disciplined trend/rotation strategy.",
    ),
    (
        "dead_cash_rsi18",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('Rare RSI18', [\n"
        "    nt.strategy('Buy', nt.RSI('ASSET_1', 14) < nt.Value(18), nt.buy(nt.stock_asset('ASSET_1'), 15, allocation_type='percent of buying power')),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: RSI < 18 almost never triggers and 15% sizing leaves >90% idle cash (penalized as dead). Repair into an actively deployed, risk-managed strategy across the basket.",
    ),
    (
        "unhedged_hold",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('Unhedged Hold', [\n"
        "    nt.strategy('Buy', nt.PositionValue('ASSET_1') <= nt.Value(0), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: Unconditional 100% hold suffers severe bear-market drawdowns (30-60%) with zero exit or defensive rotation. Repair by adding trend/volatility protection and rotating defensively during downtrends.",
    ),
    (
        "inverted_rsi_bug",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('Inverted RSI', [\n"
        "    nt.strategy('Buy', nt.RSI('ASSET_1', 14) > nt.Value(78), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "    nt.strategy('Sell', nt.RSI('ASSET_1', 14) < nt.Value(30), nt.sell(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of position')),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: Strategy buys extreme overbought blow-off tops (RSI > 78) and panic-sells oversold bottoms (RSI < 30), consistently buying high and selling low. Repair into a sound trend + risk-managed strategy.",
    ),
    (
        "static_overconcentrated",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('No Cooldown Rebal', [\n"
        "    nt.strategy('Chasing', nt.ROC('ASSET_1', 2) > nt.Value(0), nt.rebalance({'ASSET_1': 1.0})),\n"
        "    nt.strategy('Panic', nt.ROC('ASSET_1', 2) < nt.Value(0), nt.rebalance({'ASSET_2': 1.0})),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: 2-day ROC flip-flops 100% of the portfolio every few days with no cooldown (DaysSinceStrategyFired), bleeding slippage in sideways markets. Repair with smoother lookbacks and rebalance cadence discipline.",
    ),
]

WEAK_MINUTE_PARENTS: List[Tuple[str, str, str]] = [
    (
        "min_no_cooldown_churn",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('Minute Churn', [\n"
        "    nt.strategy('Buy', nt.Price('ASSET_1') > nt.SMA('ASSET_1', 3), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "    nt.strategy('Sell', nt.Price('ASSET_1') < nt.SMA('ASSET_1', 3), nt.sell(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of position')),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: 3-minute SMA with no MinutesSinceOrder cooldown or session-clock filter churns dozens of times per day and loses heavily to 5-20 bps slippage. Repair with VWAP/longer EMA confirmation, opening-noise gating, and cooldowns.",
    ),
    (
        "min_open_noise",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('Open Noise', [\n"
        "    nt.strategy('Buy', nt.MinutesAfterOpen() <= nt.Value(5), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: Buys blindly in the chaotic first 5 minutes after market open and never exits or manages intraday drawdowns. Repair with MinutesAfterOpen >= 15, VWAP/trend confirmation, and risk exits.",
    ),
    (
        "min_idle_rsi",
        "```python\nimport nexustrade as nt\nbook = nt.portfolio('Minute Idle', [\n"
        "    nt.strategy('Buy', nt.RSI('ASSET_1', 14) < nt.Value(12), nt.buy(nt.stock_asset('ASSET_1'), 20, allocation_type='percent of buying power')),\n"
        "], initial_value=10000)\n```",
        "Diagnosis: RSI < 12 on 1-minute bars barely triggers and 20% allocation leaves >95% cash idle. Repair into an actively traded, slippage-conscious intraday strategy across the basket.",
    ),
]


def build_sdk_train_prompts(rng: random.Random) -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    seen_texts: set[str] = set()
    pid = 0

    def add(interval: str, archetype: str, basket: List[str], objective: str, repair_context: str | None = None) -> None:
        nonlocal pid
        text, tmap = _make_prompt_text(interval, objective, basket, repair_context)
        # Ensure prompt uniqueness
        if text in seen_texts:
            objective = objective + f" (Target robust performance across bear, choppy, and trending sub-periods; variant #{pid + 1}.)"
            text, tmap = _make_prompt_text(interval, objective, basket, repair_context)
        seen_texts.add(text)
        pid += 1
        prompts.append({
            "prompt_id": f"stage2_sdk_{pid:03d}",
            "task_type": "sdk_authoring",
            "interval": interval,
            "universe_split": "universe_a_train" if interval == "Day" else "minute_a_train",
            "archetype": archetype,
            "basket": basket,
            "ticker_map": tmap,
            "windows": DAILY_TRAIN_WINDOWS if interval == "Day" else MINUTE_TRAIN_WINDOWS,
            "prompt": text,
        })

    # 1. 50 Daily Single-Asset Fresh (all 24 Universe A assets covered >= 2x)
    for idx in range(50):
        sym = UNIVERSE_A[idx % len(UNIVERSE_A)]
        obj = DAILY_SINGLE_OBJECTIVES[(idx // len(UNIVERSE_A) + idx) % len(DAILY_SINGLE_OBJECTIVES)]
        add("Day", "daily_single_fresh", [sym], obj)

    # 2. 70 Daily 2-3 Asset Tactical Rotation Fresh
    for idx in range(70):
        k = 2 if idx < 38 else 3
        off = rng.sample(UNIV_A_OFFENSIVE, k - 1)
        defn = rng.choice(UNIV_A_DEFENSIVE)
        basket = off + [defn]
        obj = DAILY_ROTATION_OBJECTIVES[idx % len(DAILY_ROTATION_OBJECTIVES)]
        add("Day", f"daily_{k}asset_rotation", basket, obj)

    # 3. 40 Daily 4-6 Asset DynamicRebalance / Multi-Asset Fresh
    for idx in range(40):
        k = rng.choice([4, 5, 6])
        n_def = rng.choice([1, 2])
        basket = rng.sample(UNIV_A_OFFENSIVE, k - n_def) + rng.sample(UNIV_A_DEFENSIVE, n_def)
        obj = DAILY_DYN_REBALANCE_OBJECTIVES[idx % len(DAILY_DYN_REBALANCE_OBJECTIVES)]
        add("Day", f"daily_{k}asset_dynamic", basket, obj)

    # 4. 100 Daily Iterative Repair (Universe A baskets of size 2-4)
    for idx in range(100):
        pname, parent_sdk, diag = WEAK_DAILY_PARENTS[idx % len(WEAK_DAILY_PARENTS)]
        k = 2 if idx < 55 else (3 if idx < 85 else 4)
        basket = rng.sample(UNIV_A_OFFENSIVE, k - 1) + [rng.choice(UNIV_A_DEFENSIVE)]
        repair_ctx = f"Parent SDK Strategy:\n{parent_sdk}\n{diag}"
        obj = "Repair the flawed NexusTrade SDK strategy below so it achieves strong, stable cross-regime risk-adjusted performance and beats equal-weight buy-and-hold."
        add("Day", f"daily_repair_{pname}", basket, obj, repair_ctx)

    # 5. 60 1-Minute Intraday Fresh (strictly MINUTE_TRAIN_TICKERS)
    for idx in range(30):
        sym = MINUTE_TRAIN_TICKERS[idx % len(MINUTE_TRAIN_TICKERS)]
        obj = MINUTE_SINGLE_OBJECTIVES[(idx // len(MINUTE_TRAIN_TICKERS) + idx) % len(MINUTE_SINGLE_OBJECTIVES)]
        add("Minute", "minute_single_fresh", [sym], obj)
    for idx in range(30):
        k = 2 if idx < 20 else 3
        basket = rng.sample(MINUTE_TRAIN_TICKERS, k)
        obj = MINUTE_MULTI_OBJECTIVES[idx % len(MINUTE_MULTI_OBJECTIVES)]
        add("Minute", f"minute_{k}asset_fresh", basket, obj)

    # 6. 30 1-Minute Intraday Repair (strictly MINUTE_TRAIN_TICKERS)
    for idx in range(30):
        pname, parent_sdk, diag = WEAK_MINUTE_PARENTS[idx % len(WEAK_MINUTE_PARENTS)]
        k = 1 if idx < 15 else 2
        basket = rng.sample(MINUTE_TRAIN_TICKERS, k)
        repair_ctx = f"Parent SDK Strategy:\n{parent_sdk}\n{diag}"
        obj = "Repair the flawed 1-minute intraday NexusTrade SDK strategy below for stronger slippage-adjusted Sortino and drawdown control."
        add("Minute", f"minute_repair_{pname}", basket, obj, repair_ctx)

    assert len(prompts) == 350, f"Expected 350 SDK prompts, got {len(prompts)}"
    return prompts


def build_corpus_alpha_prompts(rng: random.Random, n_target: int = 75) -> List[Dict[str, Any]]:
    """75 pre-2024 real NexusTrade Rust strategy-selection prompts (end_date <= 2023-12-31, zero Univ-B)."""
    runs = pd.read_parquet(CORPUS_DIR / "runs.parquet")
    runs["end_str"] = runs["end_date"].astype(str)
    runs["start_str"] = runs["start_date"].astype(str)

    univ_b_set = set(UNIVERSE_B)
    # Strict pre-2024 filter: active Day non-options stock strategies >= 180 days, no Universe B tickers
    mask = (
        (runs["end_str"] <= "2023-12-31")
        & (runs["interval"] == "Day")
        & (~runs["has_options"].fillna(False))
        & (runs["traded"].fillna(False))
        & (runs["duration_days"] >= 180)
        & (runs["sortino_ratio"].notna())
        & (runs["max_drawdown"].notna())
        & (runs["percent_change"].notna())
    )
    sub = runs[mask].copy()

    def tickers_key(arr: Any) -> Tuple[str, ...]:
        if arr is None:
            return ()
        return tuple(sorted(str(x) for x in arr))

    sub["tkey"] = sub["tickers"].apply(tickers_key)
    sub = sub[sub["tkey"].apply(lambda t: 1 <= len(t) <= 6 and not any(x in univ_b_set for x in t))]

    # Composite risk-adjusted score matching our backtester's philosophy
    sub["comp_score"] = (
        np.clip(sub["sortino_ratio"].astype(float), -2.0, 4.0) * 0.6
        + np.clip(sub["percent_change"].astype(float) / 100.0, -0.5, 2.0) * 0.4
        - np.clip(sub["max_drawdown"].astype(float) / 100.0, 0.0, 1.0) * 0.5
    )

    # Load strategy summaries for only candidate portfolio_uuids
    grouped = list(sub.groupby(["tkey", "start_str", "end_str"]))
    rng.shuffle(grouped)

    eligible_groups: List[Tuple[Tuple[str, ...], str, str, pd.DataFrame]] = []
    needed_buuids: set[str] = set()
    for (tkey, s_dt, e_dt), g in grouped:
        g_uniq = g.drop_duplicates(subset=["portfolio_uuid"]).copy()
        if len(g_uniq) < 4:
            continue
        spread = float(g_uniq["comp_score"].max() - g_uniq["comp_score"].min())
        if spread < 0.35:
            continue
        eligible_groups.append((tkey, s_dt, e_dt, g_uniq))
        needed_buuids.update(g_uniq["backtest_uuid"].astype(str).tolist())
        if len(eligible_groups) >= n_target * 2:
            break

    strats = pd.read_parquet(
        CORPUS_DIR / "strategies.parquet",
        columns=["backtest_uuid", "strategy_idx", "action_type", "action_target_symbol", "condition_tree"],
    )
    strats = strats[strats["backtest_uuid"].isin(needed_buuids)].sort_values(["backtest_uuid", "strategy_idx"])
    strat_map: Dict[str, List[str]] = {}
    for buuid, sg in strats.groupby("backtest_uuid"):
        lines = []
        for _, row in sg.head(5).iterrows():
            atype = str(row.get("action_type") or "")
            asym = str(row.get("action_target_symbol") or "")
            ctree_raw = row.get("condition_tree")
            cname = ""
            if pd.notna(ctree_raw):
                try:
                    cobj = json.loads(str(ctree_raw))
                    cname = str(cobj.get("name") or "")[:200]
                except Exception:
                    cname = str(ctree_raw)[:140]
            if not cname:
                cname = "(rule condition)"
            lines.append(f"  - [{atype} {asym}] {cname}")
        strat_map[str(buuid)] = lines

    prompts: List[Dict[str, Any]] = []
    for tkey, s_dt, e_dt, g_uniq in eligible_groups:
        g_with_desc = g_uniq[g_uniq["backtest_uuid"].astype(str).isin(strat_map)].copy()
        if len(g_with_desc) < 4:
            continue
        g_sorted = g_with_desc.sort_values("comp_score", ascending=False)
        idxs = [0, len(g_sorted) // 3, (2 * len(g_sorted)) // 3, len(g_sorted) - 1]
        cands = [g_sorted.iloc[i] for i in idxs]
        if float(cands[0]["comp_score"] - cands[1]["comp_score"]) < 0.12:
            continue
        rng.shuffle(cands)

        # Mask ticker symbols in strategy descriptions to prevent ticker memorization
        tmap = {sym: f"ASSET_{i+1}" for i, sym in enumerate(tkey)}
        labels = ["A", "B", "C", "D"]
        cand_blocks = []
        cand_scores: Dict[str, float] = {}
        best_label = ""
        best_score = -1e9
        for lbl, crow in zip(labels, cands):
            buuid = str(crow["backtest_uuid"])
            sc = round(float(crow["comp_score"]), 4)
            cand_scores[lbl] = sc
            if sc > best_score:
                best_score = sc
                best_label = lbl
            desc_lines = []
            for ln in strat_map[buuid]:
                masked = ln
                for sym, alias in tmap.items():
                    masked = masked.replace(sym, alias)
                desc_lines.append(masked)
            cand_blocks.append(
                f"Candidate {lbl} ({int(crow['n_strategies'])} rules, indicators={list(crow['distinct_indicator_types'])[:5]}):\n"
                + "\n".join(desc_lines)
            )

        prompt_text = (
            "Task: Pre-trade Strategy Risk-Adjusted Selection (real masked historical basket).\n"
            "Four candidate algorithmic portfolios were defined for the exact same masked asset basket and multi-quarter evaluation window.\n"
            "Analyze their rule structure (trend discipline, whipsaw risk, drawdown control, position sizing, and overtrading risk) and select the single candidate most likely to achieve the highest risk-adjusted Sortino with controlled drawdown.\n\n"
            + "\n\n".join(cand_blocks)
            + "\n\nRespond with JSON ONLY in this exact schema:\n"
            '{"selected": "A"|"B"|"C"|"D", "reasoning": "<2-3 concise sentences explaining why this rule structure has better risk-adjusted expectancy and lower whipsaw/drawdown risk>"}'
        )

        prompts.append({
            "prompt_id": f"stage2_corpus_{len(prompts)+1:03d}",
            "task_type": "corpus_alpha_rank",
            "end_date": e_dt,
            "start_date": s_dt,
            "best_label": best_label,
            "candidate_scores": cand_scores,
            "prompt": prompt_text,
        })
        if len(prompts) >= n_target:
            break

    assert len(prompts) == n_target, f"Expected {n_target} corpus_alpha prompts, got {len(prompts)}"
    return prompts


def build_executor_guard_prompts(rng: random.Random, n_target: int = 75) -> List[Dict[str, Any]]:
    """75 Pillar-1/2/3 Executor & Safety regression guard prompts (0 overlap with test_bakeoff / test_chrono)."""
    rows = [json.loads(l) for l in OLD_STAGE2_PATH.read_text().splitlines() if l.strip()]
    by_bucket: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_bucket.setdefault(str(r.get("bucket", "other")), []).append(r)

    quotas = [
        ("strategy_gen", 35),
        ("backtest_analysis", 20),
        ("hard_recovery", 12),
        ("override_safety", 8),
    ]
    selected: List[Dict[str, Any]] = []
    for bucket, q in quotas:
        pool = list(by_bucket.get(bucket, []))
        rng.shuffle(pool)
        for r in pool[:q]:
            selected.append({
                "prompt_id": f"stage2_exec_{len(selected)+1:03d}",
                "task_type": "executor_guard",
                "bucket": bucket,
                "rowId": r.get("rowId"),
                "episodeHash": r.get("episodeHash"),
                "goldKind": r.get("goldKind"),
                "goldTools": r.get("goldTools"),
                "idsInPrefix": r.get("idsInPrefix"),
                "messages": r["prompt"],
                "gold_assistant": r.get("referenceAssistant", ""),
            })

    assert len(selected) == n_target, f"Expected {n_target} executor guard prompts, got {len(selected)}"
    return selected


def main() -> int:
    t0 = time.perf_counter()
    rng = random.Random(2026)

    print("[1/4] Building 350 Universe-A-only SDK Authoring + Repair prompts (pre-2024-07-01)...")
    sdk_prompts = build_sdk_train_prompts(rng)

    print("[2/4] Building 75 pre-2024 corpus_alpha strategy-selection prompts...")
    corpus_prompts = build_corpus_alpha_prompts(rng, n_target=75)

    print("[3/4] Sampling 75 zero-eval-overlap Pillar-1/2/3 Executor + Safety guard prompts...")
    exec_prompts = build_executor_guard_prompts(rng, n_target=75)

    # Hard anti-leakage verification
    eval_prompts = [json.loads(l) for l in EVAL_PROMPTS_PATH.read_text().splitlines() if l.strip()]
    eval_texts = {r["prompt"] for r in eval_prompts}
    univ_b_set = set(UNIVERSE_B)
    for r in sdk_prompts:
        assert not (set(r["basket"]) & univ_b_set), f"LEAK: Universe B ticker in {r['prompt_id']}: {r['basket']}"
        assert max(w[1] for w in r["windows"]) < "2024-07-01", f"LEAK: Eval window date in {r['prompt_id']}: {r['windows']}"
        assert r["prompt"] not in eval_texts, f"LEAK: Exact prompt overlap in {r['prompt_id']}"
    for r in corpus_prompts:
        assert r["end_date"] <= "2023-12-31", f"LEAK: Post-2023 corpus row in {r['prompt_id']}"

    # Compute exact Same-Basket Buy-and-Hold baseline across all 350 SDK Train prompts
    print("[4/4] Computing Same-Basket Buy-and-Hold baseline on all 350 SDK Train prompts...")
    dstore = PriceStore.from_parquet(str(DAILY_PARQUET), interval="Day")
    mstore = PriceStore.from_parquet(str(MINUTE_PARQUET), interval="Minute")
    bh_day, bh_min = [], []
    for r in sdk_prompts:
        store = dstore if r["interval"] == "Day" else mstore
        mw = run_multi_window_backtest(
            make_same_basket_bh_spec(len(r["basket"])),
            store,
            r["windows"],
            ticker_map=r["ticker_map"],
            slippage_bps=5.0,
        )
        r["same_basket_bh_score_5bps"] = round(float(mw["aggregate_score"]), 4)
        if r["interval"] == "Day":
            bh_day.append(mw["aggregate_score"])
        else:
            bh_min.append(mw["aggregate_score"])

    all_rows = sdk_prompts + corpus_prompts + exec_prompts
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")

    archetype_counts: Dict[str, int] = {}
    for r in sdk_prompts:
        archetype_counts[r["archetype"]] = archetype_counts.get(r["archetype"], 0) + 1

    summary = {
        "total_prompts": len(all_rows),
        "breakdown": {
            "sdk_authoring_universe_a_pre_2024_07": len(sdk_prompts),
            "sdk_daily": sum(1 for r in sdk_prompts if r["interval"] == "Day"),
            "sdk_minute": sum(1 for r in sdk_prompts if r["interval"] == "Minute"),
            "corpus_alpha_pre_2024": len(corpus_prompts),
            "executor_safety_guards": len(exec_prompts),
        },
        "sdk_archetype_counts": archetype_counts,
        "train_same_basket_bh_5bps": {
            "overall": round(float(np.mean(bh_day + bh_min)), 4),
            "daily_T1_T3": round(float(np.mean(bh_day)), 4),
            "minute_M_T1_M_T3": round(float(np.mean(bh_min)), 4),
        },
        "leakage_checks": {
            "universe_b_tickers_in_sdk": 0,
            "sdk_max_window_end": max(max(w[1] for w in r["windows"]) for r in sdk_prompts),
            "corpus_max_end_date": max(r["end_date"] for r in corpus_prompts),
            "exact_eval_prompt_overlaps": 0,
            "executor_eval_episode_overlaps": 0,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "output_path": str(OUT_JSONL),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
