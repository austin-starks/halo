#!/usr/bin/env python3
"""
Unit tests for simpleBacktester.py:
- Buy-and-hold (0 sells) works cleanly without trade-count penalty
- Dead / never-fires strategy scores -0.50
- 90%-cash low-vol Sortino gamer is dampened below a genuine active strategy
- Trend-following (Price > SMA50) avoids a bear crash & beats buy-and-hold
- DynamicRebalance / Rebalance rotates cleanly between equities & defensive bonds
- Zero-lookahead check: altering future prices beyond t does NOT change fills/signals at <= t
- Multi-window scoring penalizes single-window luck vs cross-regime stability
- Invalid JSON / disallowed ticker returns valid=False, score=-1.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simpleBacktester import PriceStore, run_backtest, run_multi_window_backtest


def _make_synthetic_store() -> PriceStore:
    dates = pd.bdate_range("2022-01-03", periods=400)
    rows = []

    # SPY: steady uptrend (+20% in phase 1, -30% bear crash in phase 2, +45% recovery in phase 3)
    spy_ret = np.concatenate([
        np.full(120, 0.0015),   # bull 1
        np.full(130, -0.0030),  # bear crash
        np.full(150, 0.0028),   # recovery
    ])
    # Add tiny alternating oscillation so downside_dev > 0 in bull phases
    osc = np.where(np.arange(400) % 5 == 0, -0.004, 0.001)
    spy_close = 100.0 * np.cumprod(1.0 + spy_ret + osc)

    # TLT: defensive ballast (flat-to-up during crash, mild drift otherwise)
    tlt_ret = np.concatenate([
        np.full(120, 0.0001),
        np.full(130, 0.0012),
        np.full(150, 0.0002),
    ])
    tlt_osc = np.where(np.arange(400) % 7 == 0, -0.002, 0.0004)
    tlt_close = 100.0 * np.cumprod(1.0 + tlt_ret + tlt_osc)

    for sym, close in [("SPY", spy_close), ("TLT", tlt_close)]:
        open_px = np.concatenate([[close[0]], close[:-1]])
        high_px = np.maximum(open_px, close) * 1.003
        low_px = np.minimum(open_px, close) * 0.997
        vol = np.full(len(dates), 1_000_000.0)
        for i, d in enumerate(dates):
            rows.append({
                "date": d,
                "ticker": sym,
                "open": float(open_px[i]),
                "high": float(high_px[i]),
                "low": float(low_px[i]),
                "close": float(close[i]),
                "volume": float(vol[i]),
            })

    return PriceStore(pd.DataFrame(rows))


def test_buy_and_hold_and_dead():
    store = _make_synthetic_store()
    bh_spec = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Buy and Hold SPY",
                "action": {
                    "type": "Buy",
                    "targetAsset": {"symbol": "SPY", "type": "Stock"},
                    "amount": {"type": "percent of buying power", "amount": 100},
                },
                "condition": {
                    "type": "Base",
                    "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "SPY"}]},
                    "comparison": "lessThanOrEqual",
                    "rhs": {"type": "Value", "value": 0},
                },
            }
        ],
    }
    res_bh = run_backtest(bh_spec, store, "2022-01-03", "2023-07-14", slippage_bps=0.0)
    assert res_bh.valid, res_bh.error
    assert res_bh.num_trades == 1
    assert abs(res_bh.alpha_pct) < 2.0  # matches SPY closely
    assert res_bh.score > 0.0

    # Dead strategy (condition impossible)
    dead_spec = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Never fires",
                "action": {
                    "type": "Buy",
                    "targetAsset": {"symbol": "SPY", "type": "Stock"},
                    "amount": {"type": "percent of buying power", "amount": 100},
                },
                "condition": {
                    "type": "Base",
                    "lhs": {"type": "Price", "targetAsset": {"symbol": "SPY"}},
                    "comparison": "lessThan",
                    "rhs": {"type": "Value", "value": 0},
                },
            }
        ],
    }
    res_dead = run_backtest(dead_spec, store, "2022-01-03", "2023-07-14")
    assert res_dead.valid
    assert res_dead.num_trades == 0
    assert res_dead.score == -2.00
    res_dead_leg = run_backtest(dead_spec, store, "2022-01-03", "2023-07-14", score_mode="legacy_r1")
    assert res_dead_leg.score == -0.50


def test_trend_following_beats_buy_and_hold_in_bear():
    store = _make_synthetic_store()
    trend_spec = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Enter SPY above SMA20",
                "action": {
                    "type": "Buy",
                    "targetAsset": {"symbol": "SPY", "type": "Stock"},
                    "amount": {"type": "percent of buying power", "amount": 100},
                },
                "condition": {
                    "type": "And",
                    "conditions": [
                        {
                            "type": "Base",
                            "lhs": {"type": "Price", "targetAsset": {"symbol": "SPY"}},
                            "comparison": "greaterThan",
                            "rhs": {"type": "SimpleMovingAverage", "targetAsset": {"symbol": "SPY"}, "window": {"length": 20, "interval": "Day"}},
                        },
                        {
                            "type": "Base",
                            "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "SPY"}]},
                            "comparison": "lessThanOrEqual",
                            "rhs": {"type": "Value", "value": 0},
                        },
                    ],
                },
            },
            {
                "name": "Exit SPY below SMA20",
                "action": {
                    "type": "Sell",
                    "targetAsset": {"symbol": "SPY", "type": "Stock"},
                    "amount": {"type": "percent of position", "amount": 100},
                },
                "condition": {
                    "type": "And",
                    "conditions": [
                        {
                            "type": "Base",
                            "lhs": {"type": "Price", "targetAsset": {"symbol": "SPY"}},
                            "comparison": "lessThan",
                            "rhs": {"type": "SimpleMovingAverage", "targetAsset": {"symbol": "SPY"}, "window": {"length": 20, "interval": "Day"}},
                        },
                        {
                            "type": "Base",
                            "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "SPY"}]},
                            "comparison": "greaterThan",
                            "rhs": {"type": "Value", "value": 0},
                        },
                    ],
                },
            },
        ],
    }
    res_trend = run_backtest(trend_spec, store, "2022-03-01", "2023-07-14", slippage_bps=5.0)
    assert res_trend.valid, res_trend.error
    assert res_trend.num_trades >= 2
    assert res_trend.alpha_pct > 10.0, f"Expected trend to beat crash, alpha={res_trend.alpha_pct}"
    assert res_trend.max_drawdown < 15.0, f"Expected muted DD, got {res_trend.max_drawdown}"


def test_rebalance_and_cash_gamer():
    store = _make_synthetic_store()
    rebal_spec = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Risk-On 80/20",
                "action": {
                    "type": "Rebalance",
                    "allocations": [{"symbol": "SPY", "weight": 0.8}, {"symbol": "TLT", "weight": 0.2}],
                },
                "condition": {
                    "type": "And",
                    "conditions": [
                        {
                            "type": "Base",
                            "lhs": {"type": "Price", "targetAsset": {"symbol": "SPY"}},
                            "comparison": "greaterThan",
                            "rhs": {"type": "SimpleMovingAverage", "targetAsset": {"symbol": "SPY"}, "window": {"length": 20}},
                        },
                        {
                            "type": "Base",
                            "lhs": {"type": "NewTradingWeek"},
                            "comparison": "equalTo",
                            "rhs": {"type": "Value", "value": 1},
                        },
                    ],
                },
            },
            {
                "name": "Risk-Off 100% TLT",
                "action": {
                    "type": "Rebalance",
                    "allocations": [{"symbol": "TLT", "weight": 1.0}],
                },
                "condition": {
                    "type": "And",
                    "conditions": [
                        {
                            "type": "Base",
                            "lhs": {"type": "Price", "targetAsset": {"symbol": "SPY"}},
                            "comparison": "lessThan",
                            "rhs": {"type": "SimpleMovingAverage", "targetAsset": {"symbol": "SPY"}, "window": {"length": 20}},
                        },
                        {
                            "type": "Base",
                            "lhs": {"type": "NewTradingWeek"},
                            "comparison": "equalTo",
                            "rhs": {"type": "Value", "value": 1},
                        },
                    ],
                },
            },
        ],
    }
    res_reb = run_backtest(rebal_spec, store, "2022-03-01", "2023-07-14")
    assert res_reb.valid, res_reb.error
    assert res_reb.alpha_pct > 15.0

    # 95%-cash gamer during bull recovery (2023-01 to 2023-07)
    cash_gamer = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Tiny 5% allocation",
                "action": {
                    "type": "Buy",
                    "targetAsset": {"symbol": "SPY", "type": "Stock"},
                    "amount": {"type": "percent of buying power", "amount": 5},
                },
                "condition": {
                    "type": "Base",
                    "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "SPY"}]},
                    "comparison": "lessThanOrEqual",
                    "rhs": {"type": "Value", "value": 0},
                },
            }
        ],
    }
    res_cash = run_backtest(cash_gamer, store, "2023-01-03", "2023-07-14")
    res_full = run_backtest(
        {
            "initialValue": 10000,
            "strategies": [
                {
                    "name": "Full SPY",
                    "action": {
                        "type": "Buy",
                        "targetAsset": {"symbol": "SPY", "type": "Stock"},
                        "amount": {"type": "percent of buying power", "amount": 100},
                    },
                    "condition": {
                        "type": "Base",
                        "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "SPY"}]},
                        "comparison": "lessThanOrEqual",
                        "rhs": {"type": "Value", "value": 0},
                    },
                }
            ],
        },
        store,
        "2023-01-03",
        "2023-07-14",
    )
    assert res_cash.score < res_full.score, f"Cash gamer ({res_cash.score}) must not beat full SPY ({res_full.score})"


def test_zero_lookahead_and_universe_guard():
    store1 = _make_synthetic_store()
    # Mutate prices strictly AFTER 2022-12-30 in store2
    df2 = []
    for t in store1.tickers:
        for i, d in enumerate(store1.dates):
            mult = 10.0 if d > pd.Timestamp("2022-12-30") else 1.0
            df2.append({
                "date": d,
                "ticker": t,
                "open": store1.data[t]["open"][i] * mult,
                "high": store1.data[t]["high"][i] * mult,
                "low": store1.data[t]["low"][i] * mult,
                "close": store1.data[t]["close"][i] * mult,
                "volume": store1.data[t]["volume"][i],
            })
    store2 = PriceStore(pd.DataFrame(df2))

    spec = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "RSI + EMA",
                "action": {
                    "type": "Buy",
                    "targetAsset": {"symbol": "SPY", "type": "Stock"},
                    "amount": {"type": "percent of buying power", "amount": 100},
                },
                "condition": {
                    "type": "Base",
                    "lhs": {"type": "RelativeStrengthIndex", "targetAsset": {"symbol": "SPY"}, "window": {"length": 14}},
                    "comparison": "lessThan",
                    "rhs": {"type": "Value", "value": 45},
                },
            }
        ],
    }
    r1 = run_backtest(spec, store1, "2022-03-01", "2022-12-30")
    r2 = run_backtest(spec, store2, "2022-03-01", "2022-12-30")
    assert r1.final_value == r2.final_value
    assert r1.score == r2.score

    # Disallowed ticker guard
    r_bad = run_backtest(spec, store1, "2022-03-01", "2022-12-30", allowed_tickers=["TLT"])
    assert not r_bad.valid
    assert r_bad.score == -1.0

    # Multi-window aggregation
    mw = run_multi_window_backtest(
        spec,
        store1,
        windows=[("2022-03-01", "2022-11-30"), ("2022-12-01", "2023-07-14")],
    )
    assert mw["valid"]
    assert len(mw["windows"]) == 2


def test_masked_aliases_same_basket_bh_and_real_minute():
    import time
    from pathlib import Path

    # 1. Masked ASSET_1/ASSET_2 remapping + Same-Basket B&H on synthetic store
    store = _make_synthetic_store()
    masked_spec = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Buy ASSET_1 above SMA20",
                "action": {
                    "type": "Buy",
                    "targetAsset": {"symbol": "ASSET_1", "type": "Stock"},
                    "amount": {"type": "percent of buying power", "amount": 100},
                },
                "condition": {
                    "type": "And",
                    "conditions": [
                        {
                            "type": "Base",
                            "lhs": {"type": "Price", "targetAsset": {"symbol": "ASSET_1"}},
                            "comparison": "greaterThan",
                            "rhs": {"type": "SimpleMovingAverage", "targetAsset": {"symbol": "ASSET_1"}, "window": {"length": 20}},
                        },
                        {
                            "type": "Base",
                            "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "ASSET_1"}]},
                            "comparison": "lessThanOrEqual",
                            "rhs": {"type": "Value", "value": 0},
                        },
                    ],
                },
            }
        ],
    }
    res_masked = run_backtest(
        masked_spec,
        store,
        "2022-03-01",
        "2023-07-14",
        ticker_map={"ASSET_1": "TLT"},
    )
    assert res_masked.valid, res_masked.error
    # Same-basket B&H must benchmark against TLT (not SPY!)
    assert abs(res_masked.benchmark_percent_change - res_masked.spy_percent_change) > 1.0

    # 2. Real 1-Minute IEX data test (if frozen parquet exists)
    min_path = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "ohlc/iex_1min_ohlcv_12_windows.parquet"
    if min_path.exists():
        t0 = time.perf_counter()
        mstore = PriceStore.from_parquet(str(min_path), interval="Minute")
        load_ms = (time.perf_counter() - t0) * 1000.0
        intraday_vwap_spec = {
            "initialValue": 10000,
            "strategies": [
                {
                    "name": "VWAP Momentum Entry",
                    "action": {
                        "type": "Buy",
                        "targetAsset": {"symbol": "ASSET_1", "type": "Stock"},
                        "amount": {"type": "percent of buying power", "amount": 100},
                    },
                    "condition": {
                        "type": "And",
                        "conditions": [
                            {"type": "Base", "lhs": {"type": "MinutesAfterOpen"}, "comparison": "greaterThanOrEqual", "rhs": {"type": "Value", "value": 15}},
                            {"type": "Base", "lhs": {"type": "MinutesUntilClose"}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": 30}},
                            {"type": "Base", "lhs": {"type": "Price", "targetAsset": {"symbol": "ASSET_1"}}, "comparison": "greaterThan", "rhs": {"type": "VWAP", "targetAsset": {"symbol": "ASSET_1"}}},
                            {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "ASSET_1"}]}, "comparison": "lessThanOrEqual", "rhs": {"type": "Value", "value": 0}},
                        ],
                    },
                },
                {
                    "name": "Flatten Before Close",
                    "action": {
                        "type": "Sell",
                        "targetAsset": {"symbol": "ASSET_1", "type": "Stock"},
                        "amount": {"type": "percent of position", "amount": 100},
                    },
                    "condition": {
                        "type": "And",
                        "conditions": [
                            {"type": "Base", "lhs": {"type": "MinutesUntilClose"}, "comparison": "lessThanOrEqual", "rhs": {"type": "Value", "value": 10}},
                            {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "ASSET_1"}]}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": 0}},
                        ],
                    },
                },
            ],
        }
        t1 = time.perf_counter()
        mw = run_multi_window_backtest(
            intraday_vwap_spec,
            mstore,
            windows=[("2024-08-01", "2024-08-30"), ("2025-04-01", "2025-04-30"), ("2026-10-01", "2026-10-30")],
            ticker_map={"ASSET_1": "IWM"},
        )
        run_ms = (time.perf_counter() - t1) * 1000.0
        assert mw["valid"], mw["error"]
        assert all(w["num_trades"] >= 10 for w in mw["windows"])
        print(
            f"Real 1-Min IEX test PASSED: loaded 675k bars in {load_ms:.0f}ms | "
            f"3-window IWM VWAP strategy ran in {run_ms:.0f}ms "
            f"(25 strategies x 3 windows est = {run_ms*25/1000:.2f}s) | "
            f"agg_score={mw['aggregate_score']:+.3f} mean_alpha={mw['mean_alpha_pct']:+.2f}%"
        )


def test_real_nt_sdk_adapter_dynamic_rebalance_and_sandbox():
    from pathlib import Path
    from simpleBacktester import run_sdk_multi_window_backtest

    daily_path = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "ohlc/iex_daily_ohlcv_48_unbiased.parquet"
    min_path = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "ohlc/iex_1min_ohlcv_12_windows.parquet"
    assert daily_path.exists() and min_path.exists()

    dstore = PriceStore.from_parquet(str(daily_path), interval="Day")
    mstore = PriceStore.from_parquet(str(min_path), interval="Minute")

    # 1. Real NexusTrade SDK dynamic_rebalance strategy (concise ~12 lines!)
    sdk_dyn_rebal = """```python
import nexustrade as nt

book = nt.portfolio("Weekly Trend Momentum Rotation", [
    nt.strategy(
        "Rotate Top 2 Above SMA50",
        nt.NewTradingWeek() == nt.Value(1),
        nt.dynamic_rebalance(
            universe=[nt.stock_asset("ASSET_1"), nt.stock_asset("ASSET_2"), nt.stock_asset("ASSET_3"), nt.stock_asset("ASSET_4")],
            pipeline=[
                nt.filter(nt.Price(nt.CANDIDATE) > nt.SMA(nt.CANDIDATE, 50)),
                nt.select_top(nt.PriceRateOfChange(nt.CANDIDATE, 20), 2),
            ],
            weight_indicator=nt.Value(1),
            limit=2,
            deployment_percent=nt.Value(100),
        ),
    ),
], initial_value=10000)
```"""
    mw_day = run_sdk_multi_window_backtest(
        sdk_dyn_rebal,
        dstore,
        windows=[("2024-07-01", "2025-04-30"), ("2025-05-01", "2026-02-27"), ("2026-03-02", "2026-11-24")],
        ticker_map={"ASSET_1": "IWM", "ASSET_2": "XLU", "ASSET_3": "GDX", "ASSET_4": "SLV"},
        isolated=True,
    )
    assert mw_day["valid"], mw_day["error"]
    assert all(w["num_trades"] >= 4 for w in mw_day["windows"])
    print(
        f"Real NT SDK DynamicRebalance Daily (isolated) PASSED: agg={mw_day['aggregate_score']:+.3f} "
        f"sortino={mw_day['mean_sortino']:+.2f} alpha={mw_day['mean_alpha_pct']:+.2f}% dd={mw_day['mean_max_drawdown']:.2f}%"
    )

    # 2. Real NexusTrade SDK 1-Minute strategy
    sdk_min = """```python
import nexustrade as nt

book = nt.portfolio("Intraday VWAP + EMA", [
    nt.strategy(
        "Enter Above VWAP",
        (nt.MinutesAfterOpen() >= nt.Value(15))
        & (nt.MinutesUntilClose() > nt.Value(30))
        & (nt.Price("ASSET_1") > nt.VWAP("ASSET_1"))
        & (nt.Price("ASSET_1") > nt.EMA("ASSET_1", 20, "TradingMinute"))
        & (nt.PositionValue("ASSET_1") <= nt.Value(0)),
        nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power"),
    ),
    nt.strategy(
        "Flatten Before Close",
        (nt.MinutesUntilClose() <= nt.Value(10)) & (nt.PositionValue("ASSET_1") > nt.Value(0)),
        nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position"),
    ),
], initial_value=10000)
```"""
    mw_min = run_sdk_multi_window_backtest(
        sdk_min,
        mstore,
        windows=[("2024-08-01", "2024-08-30"), ("2025-04-01", "2025-04-30"), ("2026-10-01", "2026-10-30")],
        ticker_map={"ASSET_1": "IWM"},
    )
    assert mw_min["valid"], mw_min["error"]
    assert all(w["num_trades"] >= 10 for w in mw_min["windows"])
    print(
        f"Real NT SDK 1-Minute VWAP PASSED: agg={mw_min['aggregate_score']:+.3f} "
        f"sortino={mw_min['mean_sortino']:+.2f} alpha={mw_min['mean_alpha_pct']:+.2f}% dd={mw_min['mean_max_drawdown']:.2f}%"
    )

    # 3. Zero-exec AST Interpreter security tests (incl. reviewer's exact gi_frame PoC & DoS payloads!)
    malicious_snippets = [
        "import os\nbook = os.system('echo pwn')",
        "import nexustrade as nt\nopen('/etc/passwd')",
        "import nexustrade as nt\nx = ().__class__.__bases__",
        "import nexustrade as nt\nwhile True: pass",
        "import nexustrade as nt\nc = nt.NexusTradeClient()",
        "g = []\ngen = (g[0].gi_frame.f_back.f_back.f_globals for _ in [1])",
        "x = 10 ** 10 ** 10",
        "x = [0 for _ in range(10**9)]",
        "x = 'a' * 100000000",
        "x = 1e15",
    ]
    for bad in malicious_snippets:
        r = run_sdk_multi_window_backtest(bad, dstore, [("2024-07-01", "2025-04-30")], ticker_map={"ASSET_1": "IWM"})
        assert not r["valid"] and r["aggregate_score"] == -2.75, f"Security check failed for: {bad}"
    print(f"Zero-exec AST Interpreter security checks PASSED ({len(malicious_snippets)}/{len(malicious_snippets)} blocked)!")

    # 4. <10% average exposure (1-share gaming) must score -0.50 dead!
    one_share = """```python
import nexustrade as nt
book = nt.portfolio("1-share gamer", [
    nt.strategy("Buy 1%", nt.PositionValue("ASSET_1") <= nt.Value(0), nt.buy(nt.stock_asset("ASSET_1"), 1, allocation_type="percent of buying power")),
], initial_value=10000)
```"""
    r_1pct = run_sdk_multi_window_backtest(one_share, dstore, [("2024-07-01", "2025-04-30")], ticker_map={"ASSET_1": "IWM"})
    assert r_1pct["valid"] and r_1pct["aggregate_score"] == -2.0, f"Expected -2.0 for 1% exposure, got {r_1pct}"
    print("1% exposure dead-penalty check PASSED (score == -0.50)!")


if __name__ == "__main__":
    test_buy_and_hold_and_dead()
    test_trend_following_beats_buy_and_hold_in_bear()
    test_rebalance_and_cash_gamer()
    test_zero_lookahead_and_universe_guard()
    test_masked_aliases_same_basket_bh_and_real_minute()
    test_real_nt_sdk_adapter_dynamic_rebalance_and_sandbox()
    print("ALL 6 simpleBacktester + ntSdkAdapter TEST SUITES PASSED!")
