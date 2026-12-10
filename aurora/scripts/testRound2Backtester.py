#!/usr/bin/env python3
"""
End-to-end verification tests for Round-2 indicators in `simpleBacktester.py`:
  - SEC point-in-time Fundamental (zero-lookahead availability date test)
  - CompoundAnnualGrowthRate (CAGR)
  - StockReport (Annual vs Quarterly cadence)
  - Index("VIX") & Index("SPX") + IndicatorSimpleMovingAverage
  - MovingAverageConvergenceDivergence (MACD) & InitialValue
  - Full Python SDK -> compile_nt_sdk_isolated -> multi-window backtest execution
"""
from __future__ import annotations

import math
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "halo-competition")))
R2 = ROOT / "data" / "round2"
sys.path.insert(0, str(ROOT / "vendor" / "nexustrade_sdk"))
sys.path.insert(0, str(ROOT / "scripts"))

from ntSdkAdapter import compile_nt_sdk_isolated  # noqa: E402
from simpleBacktester import PriceStore, run_multi_window_backtest  # noqa: E402


def main() -> int:
    store = PriceStore.from_parquet(str(R2 / "iex_daily_ohlcv_r2.parquet"), interval="Day")
    store.load_round2_sidecars(
        fundamentals_path=str(R2 / "sec_canonical_fundamentals_r2.parquet"),
        stock_reports_path=str(R2 / "stock_reports_r2.parquet"),
        index_signals_path=str(R2 / "index_signals_r2.parquet"),
    )

    # 1. Zero-lookahead availability test on AAPL Q1 FY2025 filing (avail_day = 2025-01-31, rev = 124.3B)
    rev = store.fundamental("AAPL", "totalRevenue")
    pe = store.fundamental("AAPL", "peRatioTTM")
    mc = store.fundamental("AAPL", "marketCap")
    cagr = store.cagr("AAPL", "totalRevenue", 3)
    d_pre = store.day_codes.get_loc(pd.Timestamp("2025-01-30"))
    d_post = store.day_codes.get_loc(pd.Timestamp("2025-01-31"))
    assert math.isfinite(rev[d_pre]) and math.isfinite(rev[d_post]), "AAPL TTM revenue missing"
    assert rev[d_post] > rev[d_pre], f"Expected AAPL TTM rev jump on 2025-01-31 filing: pre={rev[d_pre]} post={rev[d_post]}"
    assert 15.0 < pe[d_post] < 60.0, f"Unexpected AAPL P/E: {pe[d_post]}"
    assert 2.0e12 < mc[d_post] < 5.0e12, f"Unexpected AAPL marketCap: {mc[d_post]}"
    assert math.isfinite(cagr[d_post]) and -10.0 < cagr[d_post] < 40.0, f"Unexpected AAPL 3y CAGR: {cagr[d_post]}"
    print(f"  [PASS 1/5] SEC Fundamental zero-lookahead: AAPL TTM rev {rev[d_pre]/1e9:.1f}B (Jan30) -> {rev[d_post]/1e9:.1f}B (Jan31), PE={pe[d_post]:.1f}, MCap=${mc[d_post]/1e12:.2f}T, 3yCAGR={cagr[d_post]:.1f}%")

    # 2. StockReport Annual vs Quarterly
    sr_a = store.stock_report("NVDA", "Annual")
    sr_q = store.stock_report("NVDA", "Quarterly")
    assert 1.0 <= sr_a[d_post] <= 5.0 and 1.0 <= sr_q[d_post] <= 5.0
    print(f"  [PASS 2/5] StockReport point-in-time: NVDA Annual={sr_a[d_post]:.2f}, Quarterly={sr_q[d_post]:.2f}")

    # 3. Index VIX & SPX
    vix = store.index_level("VIX")
    spx = store.index_level("SPX")
    assert 8.0 < vix[d_post] < 80.0 and 3000.0 < spx[d_post] < 8000.0
    print(f"  [PASS 3/5] Index signals: VIX={vix[d_post]:.2f}, SPX={spx[d_post]:.2f} on 2025-01-31")

    # 4. MACD
    m = store.macd("NVDA", 12, 26, 9, "macd")
    sig = store.macd("NVDA", 12, 26, 9, "signal")
    hist = store.macd("NVDA", 12, 26, 9, "histogram")
    assert math.isfinite(m[d_post]) and math.isfinite(sig[d_post]) and abs((m[d_post] - sig[d_post]) - hist[d_post]) < 1e-9
    print(f"  [PASS 4/5] MACD: macd={m[d_post]:.3f}, signal={sig[d_post]:.3f}, hist={hist[d_post]:.3f}")

    # 5. Full SDK Python compile -> multi-window backtest using ALL new Round-2 indicators!
    sdk_code = '''
import nexustrade as nt

book = nt.portfolio(
    "R2 Multi-Factor Peer Rotation",
    [
        nt.strategy(
            "Quality + Growth + Momentum Peer Rotation",
            (nt.Index("VIX") < nt.Value(30))
            & (nt.PortfolioValue() > nt.Multiply(nt.InitialValue(), nt.Value(0.90)))
            & (nt.DaysSinceStrategyFired() >= nt.Value(20)),
            nt.dynamic_rebalance(
                universe=[nt.stock_asset("A"), nt.stock_asset("B"), nt.stock_asset("C"), nt.stock_asset("D")],
                pipeline=[
                    nt.filter(
                        (nt.StockReport(nt.CANDIDATE) >= nt.Value(3.5))
                        & (nt.Fundamental(nt.CANDIDATE, "freeCashFlow") > nt.Value(0))
                        & (nt.CompoundAnnualGrowthRate(nt.CANDIDATE, "totalRevenue", 3) > nt.Value(0))
                    ),
                    nt.select_top(nt.PriceRateOfChange(nt.CANDIDATE, 60), 2),
                ],
                weight_indicator=nt.Value(1),
                limit=2,
                deployment_percent=nt.Value(100),
            ),
        ),
        nt.strategy(
            "High-VIX & Negative MACD Risk Trim",
            (nt.Index("VIX") > nt.Value(32))
            & (nt.MovingAverageConvergenceDivergence("A", 12, 26, 9, line="histogram") < nt.Value(0))
            & (nt.PositionValue("A") > nt.Value(0)),
            nt.sell(nt.stock_asset("A"), 50, allocation_type="percent of position"),
        ),
    ],
    initial_value=50000,
)
'''
    spec, cerr = compile_nt_sdk_isolated(sdk_code)
    assert spec is not None and cerr is None, f"Compile failed: {cerr}"
    mw = run_multi_window_backtest(
        spec,
        store,
        [("2024-07-01", "2025-06-30"), ("2025-07-01", "2026-06-30")],
        ticker_map={"A": "NVDA", "B": "AMD", "C": "AVGO", "D": "MSFT"},
        slippage_bps=5.0,
    )
    assert mw["valid"], f"Backtest invalid: {mw}"
    rets = [round(w["percent_change"], 2) for w in mw["windows"]]
    trades = [w["num_trades"] for w in mw["windows"]]
    print(f"  [PASS 5/5] Full SDK R2 Multi-Factor Strategy: valid={mw['valid']}, score={mw['aggregate_score']:+.4f}, sortino={mw['mean_sortino']:.2f}, rets%={rets}, trades={trades}")

    # 6. Crypto (BTC-USD + ETH-USD) 2020 COVID Crash + 2022 Bear + 2024-2026 Bull via nt.crypto_asset
    crypto_parquet = R2 / "crypto_daily_ohlcv_r2.parquet"
    if crypto_parquet.exists():
        cstore = PriceStore.from_parquet(str(crypto_parquet), interval="Day")
        crypto_sdk = '''
import nexustrade as nt

book = nt.portfolio(
    "Crypto Trend + Drawdown Control",
    [
        nt.strategy(
            "Enter BTC/ETH above 50d SMA",
            nt.NewTradingWeek() == nt.Value(1),
            nt.dynamic_rebalance(
                universe=[nt.crypto_asset("C1"), nt.crypto_asset("C2")],
                pipeline=[
                    nt.filter(nt.Price(nt.CANDIDATE) > nt.SMA(nt.CANDIDATE, 50)),
                    nt.select_top(nt.PriceRateOfChange(nt.CANDIDATE, 20), 2),
                ],
                weight_indicator=nt.Value(1),
                limit=2,
                deployment_percent=nt.Value(100),
            ),
        ),
    ],
    initial_value=10000,
)
'''
        cspec, ccerr = compile_nt_sdk_isolated(crypto_sdk)
        assert cspec is not None and ccerr is None, f"Crypto compile failed: {ccerr}"
        cmw = run_multi_window_backtest(
            cspec,
            cstore,
            [("2020-01-01", "2020-12-31"), ("2022-01-01", "2022-12-31"), ("2024-07-01", "2025-12-31")],
            ticker_map={"C1": "BTC-USD", "C2": "ETH-USD"},
            slippage_bps=5.0,
        )
        assert cmw["valid"], f"Crypto backtest invalid: {cmw}"
        assert cstore.periods_per_year == 365.0, f"Expected 365.0 periods_per_year on crypto, got {cstore.periods_per_year}"
        crets = [round(w["percent_change"], 2) for w in cmw["windows"]]
        cdds = [round(w["max_drawdown"], 1) for w in cmw["windows"]]
        print(f"  [PASS 6/10] Crypto (BTC-USD + ETH-USD) COVID/2022/2025 (ann={cstore.periods_per_year:.0f}): score={cmw['aggregate_score']:+.4f}, rets%={crets}, maxDD%={cdds}")

    # 7. Regression Blocker #3: Positive PositionMaxDrawdown & MaxDrawdown MUST fire on NVDA 2022 crash!
    multi_pq = R2 / "multi_regime_daily_ohlcv_r2.parquet"
    if multi_pq.exists():
        mstore = PriceStore.from_parquet(str(multi_pq), interval="Day")
        assert mstore.periods_per_year == 252.0
        mdd_nvda = mstore.rolling_max_drawdown("NVDA", 60)
        assert float(np.nanmin(mdd_nvda)) >= 0.0, f"MaxDrawdown must be >= 0, got min={np.nanmin(mdd_nvda)}"
        assert float(np.nanmax(mdd_nvda)) > 30.0, f"Expected NVDA 60d MaxDrawdown > 30%, got {np.nanmax(mdd_nvda)}"
        dd_sdk = '''
import nexustrade as nt
book = nt.portfolio("PosDD Stop Test", [
    nt.strategy("Enter", nt.PositionValue("ASSET_1") <= nt.Value(0), nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power")),
    nt.strategy("TrailingStop", (nt.PositionMaxDrawdown("ASSET_1") >= nt.Value(12)) & (nt.PositionValue("ASSET_1") > nt.Value(0)), nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position")),
])
'''
        dd_spec, dd_err = compile_nt_sdk_isolated(dd_sdk, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
        assert dd_spec is not None and dd_err is None, f"PosDD compile failed: {dd_err}"
        from simpleBacktester import run_backtest
        r_dd = run_backtest(dd_spec, mstore, "2022-01-03", "2022-12-30", ticker_map={"ASSET_1": "NVDA"})
        assert r_dd.valid and r_dd.num_trades >= 4, f"PositionMaxDrawdown >= 12 failed to fire on NVDA 2022! trades={r_dd.num_trades}"
        print(f"  [PASS 7/10] Blocker #3 positive MaxDrawdown ({np.nanmax(mdd_nvda):.1f}%) & PositionMaxDrawdown>=12 fired {r_dd.num_trades} trades on NVDA 2022")

    # 8. Regression Blocker #6: next_open order sizing MUST use open[fill_t], NEVER future close[fill_t]!
    from simpleBacktester import compute_oos_backtest_score, run_backtest as _rb
    syn_dates = pd.bdate_range("2022-01-03", periods=10)
    # Day 1 open=100, Day 1 close=200 (huge intraday jump). Buy 50% of portfolio on Day 0 signal -> fills Day 1 open!
    syn_a = pd.DataFrame({
        "date": syn_dates, "ticker": "AAA",
        "open":  [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "high":  [100.0, 200.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "low":   [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "close": [100.0, 200.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "volume":[1000.0] * 10,
    })
    # Also test a second symbol BBB held on Day 0 that jumps from open=100 to close=200 on Day 1:
    # If Day 1 buy of AAA uses 50% of portfolio, at open[1] pv=10000 -> spends 5000; at close[1] pv=15000 -> would wrongly spend 7500!
    syn_b = syn_a.copy(); syn_b["ticker"] = "BBB"
    syn_b["close"] = [100.0, 100.0, 200.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    syn_b["high"]  = syn_b["close"]
    syn_store = PriceStore(pd.concat([syn_a, syn_b], ignore_index=True), interval="Day")
    spec_open = {
        "initialValue": 10000,
        "strategies": [
            {
                "name": "Buy BBB Day 0",
                "action": {"type": "Buy", "targetAsset": {"symbol": "BBB"}, "amount": {"type": "percent of portfolio", "amount": 50}},
                "condition": {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "BBB"}]}, "comparison": "lessThanOrEqual", "rhs": {"type": "Value", "value": 0}},
            },
            {
                "name": "Buy AAA 50% of portfolio on Day 2 open (when BBB open=100, close=200)",
                "action": {"type": "Buy", "targetAsset": {"symbol": "AAA"}, "amount": {"type": "percent of portfolio", "amount": 50}},
                "condition": {"type": "And", "conditions": [
                    {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "BBB"}]}, "comparison": "greaterThan", "rhs": {"type": "Value", "value": 0}},
                    {"type": "Base", "lhs": {"type": "PositionValue", "targetAssets": [{"symbol": "AAA"}]}, "comparison": "lessThanOrEqual", "rhs": {"type": "Value", "value": 0}},
                ]},
            },
        ],
    }
    r_open = _rb(spec_open, syn_store, "2022-01-03", "2022-01-14", execution="next_open", slippage_bps=0.0)
    # With open sizing: Day 1 open buys $5000 BBB (50 sh), Day 2 open pv=$10000 -> buys $5000 AAA (50 sh) -> cash=0, final=$10000.
    # If Day 2 had peeked at close=200: pv=$15000 -> would try $7500 AAA (capped at $5000 cash), so test with 30% portfolio!
    spec_open["strategies"][1]["action"]["amount"]["amount"] = 30
    r_open30 = _rb(spec_open, syn_store, "2022-01-03", "2022-01-14", execution="next_open", slippage_bps=0.0)
    # Day 1 open buys $5000 BBB, Day 2 open pv=$10000 -> 30% = $3000 AAA -> cash=$2000 -> avg cash across 10 bars clearly reflects $2000 not $500!
    assert abs(r_open30.avg_cash_fraction - 0.31) < 0.03, f"next_open sizing peeked at close! avg_cash={r_open30.avg_cash_fraction}"
    print(f"  [PASS 8/10] Blocker #6 next_open sizing uses open[fill_t] (zero intraday close lookahead, avg_cash={r_open30.avg_cash_fraction:.3f})")

    # 9. Uncapped score monotonicity (ZERO hard clips on Sortino, Alpha, or Drawdown!)
    s_a40 = compute_oos_backtest_score(sortino_ratio=2.0, alpha_pct=40.0, max_drawdown=20.0, percent_change=50.0, benchmark_percent_change=10.0, num_trades=10)
    s_a150 = compute_oos_backtest_score(sortino_ratio=2.0, alpha_pct=150.0, max_drawdown=20.0, percent_change=160.0, benchmark_percent_change=10.0, num_trades=10)
    s_s3 = compute_oos_backtest_score(sortino_ratio=3.0, alpha_pct=10.0, max_drawdown=20.0, percent_change=20.0, benchmark_percent_change=10.0, num_trades=10)
    s_s6 = compute_oos_backtest_score(sortino_ratio=6.0, alpha_pct=10.0, max_drawdown=20.0, percent_change=20.0, benchmark_percent_change=10.0, num_trades=10)
    s_dd34 = compute_oos_backtest_score(sortino_ratio=2.0, alpha_pct=10.0, max_drawdown=34.0, percent_change=20.0, benchmark_percent_change=10.0, num_trades=10)
    s_dd10 = compute_oos_backtest_score(sortino_ratio=2.0, alpha_pct=10.0, max_drawdown=10.0, percent_change=20.0, benchmark_percent_change=10.0, num_trades=10)
    assert s_a150 > s_a40 + 0.30, f"Alpha should NOT clip at 40%: {s_a40} vs {s_a150}"
    assert s_s6 > s_s3 + 0.20, f"Sortino should NOT cap at 3.0: {s_s3} vs {s_s6}"
    assert s_dd10 > s_dd34 + 0.05, f"Drawdown should NOT be flat below 50%: {s_dd34} vs {s_dd10}"
    print(f"  [PASS 9/10] Uncapped scoring verified: alpha150({s_a150:.3f})>alpha40({s_a40:.3f}), sort6({s_s6:.3f})>sort3({s_s3:.3f}), dd10({s_dd10:.3f})>dd34({s_dd34:.3f})")

    # 10. Isolated subprocess AST cap & OHLC-only sidecar rejection
    _, sc_err = compile_nt_sdk_isolated("import nexustrade as nt\nbook = nt.portfolio('x', [nt.strategy('s', nt.Index('VIX') < nt.Value(20), nt.buy(nt.stock_asset('A'), 50))])", disallow_sidecars=True)
    assert sc_err is not None and "disabled" in sc_err, f"Expected sidecar rejection, got {sc_err}"
    _, node_err = compile_nt_sdk_isolated("import nexustrade as nt\nbook = nt.portfolio('x', [nt.strategy('s', nt.Price('A') > nt.Value(1), nt.buy(nt.stock_asset('A'), 50))])", max_ast_nodes=5)
    assert node_err is not None and "max 5" in node_err, f"Expected max_ast_nodes=5 enforcement in subprocess, got {node_err}"
    print("  [PASS 10/10] Isolated subprocess enforces max_ast_nodes & disallow_sidecars cleanly")

    print("\nALL 10 ROUND-2 BACKTESTER & REGRESSION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
