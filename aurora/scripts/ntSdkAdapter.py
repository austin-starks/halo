#!/usr/bin/env python3
"""
Zero-exec pure AST interpreter for NexusTrade Python SDK (`nexustrade`, MIT-licensed,
stdlib-only) strategy scripts -> NexusTrade portfolio dict -> simpleBacktester.py.

Security architecture (defense in depth):
1. NEVER calls Python exec() or eval(). A strict recursive AST evaluator walks the
   syntax tree and permits ONLY:
   - `import nexustrade as nt` / `from nexustrade import <whitelisted>`
   - Simple local variable assignments (`x = expr`)
   - Calls to explicitly whitelisted `nt.<builder>(*args, **kwargs)` functions
   - Indicator/Condition operators: `&`, `|`, `>`, `>=`, `<`, `<=`, `==`, `!=`,
     and safe arithmetic `+`, `-`, `*`, `/` (NO `**` power operator!)
   - Bounded literals (`|num| <= 1e9`, `len(str) <= 256`), lists/tuples/dicts (`<= 64` items),
     and previously bound local variable names.
   - NO generators, NO comprehensions, NO lambdas, NO loops, NO arbitrary attribute access
     (e.g. `gi_frame.f_back.f_globals` is structurally impossible!).
2. `run_sdk_isolated(...)` executes compilation + backtesting inside a fresh child process
   with a strict wall-clock timeout and RLIMIT_AS memory cap.
"""

from __future__ import annotations

import ast
import multiprocessing
import operator
import re
import resource
import sys
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple


# Prefer the vendored MIT stdlib-only SDK inside halo-competition (zero pip install in Halo container)
_VENDOR_SDK_PATH = Path(__file__).resolve().parent.parent / "vendor" / "nexustrade_sdk"
_LOCAL_SDK_PATH = Path(os.environ.get("NEXUSTRADE_PY_SDK_DIR", str(Path(__file__).resolve().parents[1] / "vendor" / "nexustrade_sdk")))
for _p in (_VENDOR_SDK_PATH, _LOCAL_SDK_PATH):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
        break

import nexustrade as nt  # noqa: E402


SDK_SPEC_DAILY = """Write concise Python using the NexusTrade SDK (`import nexustrade as nt`) that assigns your strategy portfolio to `book = nt.portfolio(...)`. Output ONLY a ```python ... ``` code block.

SDK API (Daily OHLCV equity/ETF subset — stdlib-only, valid by construction):
- Portfolio & rules:
  `book = nt.portfolio("Name", [nt.strategy("Rule", condition, action), ...], initial_value=10000)`
- Actions:
  - `nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power" | "percent of portfolio" | "dollars")` (`amount` MUST be a plain number like `100` or `50`, NEVER `nt.Value(100)`)
  - `nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position" | "percent of portfolio" | "dollars")` (`amount` MUST be a plain number like `100` or `50`, NEVER `nt.Value(100)`)
  - `nt.dynamic_rebalance(universe=[nt.stock_asset("ASSET_1"), ...], pipeline=[nt.filter(cond_using_CANDIDATE), nt.select_top(metric_using_CANDIDATE, limit, direction="Highest"|"Lowest")], weight_indicator=nt.Value(1) or indicator_on_CANDIDATE, limit=k, deployment_percent=nt.Value(100))` (`deployment_percent` takes `nt.Value(...)`)
- Conditions: `nt.always()`, Python operators `&` (and), `|` (or), `>`, `>=`, `<`, `<=`, `==`, `!=` on indicators.
- Indicators (use `"ASSET_1"` or `nt.CANDIDATE` inside `dynamic_rebalance` pipelines):
  - `nt.Value(x)`, `nt.Price(a)`, `nt.OpeningPrice(a)`, `nt.PreviousClosingPrice(a)`, `nt.Volume(a)`
  - `nt.SMA(a, length)`, `nt.EMA(a, length)`, `nt.RSI(a, length=14)`, `nt.PriceRateOfChange(a, length=20)`
  - `nt.BollingerBand(a, length=20, num_standard_deviations=2)` (negative for lower band)
  - `nt.AverageTrueRange(a, length=14)`, `nt.PriceStdDev(a, length=20)`, `nt.MaxDrawdown(a, length=60)`, `nt.MaximumPrice(a, length=20)`, `nt.MinimumPrice(a, length=20)`
  - `nt.CrossAbove(ind1, ind2) == nt.Value(1)`, `nt.CrossBelow(ind1, ind2) == nt.Value(1)`
  - Arithmetic & lag: `nt.Plus(a, b)`, `nt.Minus(a, b)`, `nt.Multiply(a, b)`, `nt.Divide(a, b)`, `nt.IndicatorWindowAgo(ind, length, "TradingDay")`
  - Portfolio state: `nt.PositionValue(a)`, `nt.PositionPercentChange(a)`, `nt.PositionEntryPrice(a)`, `nt.PositionMaxDrawdown(a)`, `nt.PortfolioValue()`, `nt.BuyingPower()`, `nt.DaysSinceOrder(a, "Buy"|"Sell")`, `nt.DaysSinceStrategyFired()`, `nt.NewTradingWeek()`

Example:
```python
import nexustrade as nt

book = nt.portfolio("Trend Rotation", [
    nt.strategy(
        "Weekly Trend Rebalance",
        nt.NewTradingWeek() == nt.Value(1),
        nt.dynamic_rebalance(
            universe=[nt.stock_asset("ASSET_1"), nt.stock_asset("ASSET_2")],
            pipeline=[
                nt.filter(nt.Price(nt.CANDIDATE) > nt.SMA(nt.CANDIDATE, 50)),
                nt.select_top(nt.PriceRateOfChange(nt.CANDIDATE, 20), 1),
            ],
            weight_indicator=nt.Value(1),
            limit=1,
            deployment_percent=nt.Value(100),
        ),
    ),
], initial_value=10000)
```
Rules: Use ONLY the masked symbols listed below (`ASSET_1`..`ASSET_K`). Daily bars; signals evaluate at close and fill next open with 5 bps slippage. No options, shorting, loops, or imports other than `nexustrade`."""


SDK_SPEC_DAILY_R2 = """Write concise Python using the NexusTrade SDK (`import nexustrade as nt`) that assigns your strategy portfolio to `book = nt.portfolio(...)`. Output ONLY a ```python ... ``` code block.

SDK API (Daily Multi-Factor Equity Subset — Technicals + SEC Fundamentals + Market Regime + Portfolio Risk):
- Portfolio & rules:
  `book = nt.portfolio("Name", [nt.strategy("Rule", condition, action), ...], initial_value=10000)`
- Actions:
  - `nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power" | "percent of portfolio" | "dollars")` (`amount` MUST be a plain number like `100` or `50`, NEVER `nt.Value(100)`)
  - `nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position" | "percent of portfolio" | "dollars")` (`amount` MUST be a plain number like `100` or `50`, NEVER `nt.Value(100)`)
  - `nt.dynamic_rebalance(universe=[nt.stock_asset("ASSET_1"), ...], pipeline=[nt.filter(cond_using_CANDIDATE), nt.select_top(metric_using_CANDIDATE, limit, direction="Highest"|"Lowest")], weight_indicator=nt.Value(1) or indicator_on_CANDIDATE, limit=k, deployment_percent=nt.Value(100))`
- Conditions: `nt.always()`, Python operators `&` (and), `|` (or), `>`, `>=`, `<`, `<=`, `==`, `!=` on indicators.
- Technical & Price Indicators (use `"ASSET_1"` or `nt.CANDIDATE`):
  - `nt.Value(x)`, `nt.Price(a)`, `nt.OpeningPrice(a)`, `nt.PreviousClosingPrice(a)`, `nt.Volume(a)`
  - `nt.SMA(a, length)`, `nt.EMA(a, length)`, `nt.RSI(a, length=14)`, `nt.PriceRateOfChange(a, length=20)`
  - `nt.MovingAverageConvergenceDivergence(a, fast_length=12, slow_length=26, signal_length=9, line="macd"|"signal"|"histogram")`
  - `nt.BollingerBand(a, length=20, num_standard_deviations=2)`, `nt.AverageTrueRange(a, length=14)`, `nt.PriceStdDev(a, length=20)`, `nt.MaxDrawdown(a, length=60)`, `nt.MaximumPrice(a, length=20)`, `nt.MinimumPrice(a, length=20)`
  - `nt.CrossAbove(ind1, ind2) == nt.Value(1)`, `nt.CrossBelow(ind1, ind2) == nt.Value(1)`
- Point-in-Time SEC Fundamentals & Growth (100% availability-dated):
  - `nt.Fundamental(a, metric)` where `metric` is one of `"totalRevenue"`, `"grossProfit"`, `"operatingIncome"`, `"ebitda"`, `"netIncome"`, `"freeCashFlow"`, `"epsActual"`, `"totalAssets"`, `"totalLiab"`, `"marketCap"`, `"peRatioTTM"`, `"psRatioTTM"`, `"pbRatioTTM"`, `"enterpriseValue"`
  - `nt.CompoundAnnualGrowthRate(a, metric, years)` (e.g. `nt.CompoundAnnualGrowthRate(nt.CANDIDATE, "totalRevenue", 3)`)
- Market Regime & Arithmetic:
  - `nt.Index("VIX")` (Cboe volatility level, e.g. `< 25` calm / `> 30` stress), `nt.Index("SPX")` (S&P 500 level), `nt.IndicatorSimpleMovingAverage(ind, length)` (e.g. `nt.IndicatorSimpleMovingAverage(nt.Index("SPX"), 200)`)
  - `nt.Plus(a, b)`, `nt.Minus(a, b)`, `nt.Multiply(a, b)`, `nt.Divide(a, b)`, `nt.IndicatorWindowAgo(ind, length, "TradingDay")`
- Portfolio & Risk State:
  - `nt.PortfolioValue()`, `nt.InitialValue()`, `nt.BuyingPower()`, `nt.PositionValue(a)`, `nt.PositionPercentChange(a)`, `nt.PositionEntryPrice(a)`, `nt.PositionMaxDrawdown(a)` (takes ONLY 1 arg `a`, NO lookback length!), `nt.DaysSinceOrder(a, "Buy"|"Sell")`, `nt.DaysSinceStrategyFired()`, `nt.NewTradingWeek()`

Worked Example 1 (SEC Fundamental + Momentum Peer Rotation with VIX Regime Guard):
```python
import nexustrade as nt

book = nt.portfolio("Quality Growth Peer Rotation", [
    nt.strategy(
        "Monthly Quality Momentum Rebalance",
        (nt.Index("VIX") < nt.Value(28)) & (nt.DaysSinceStrategyFired() >= nt.Value(20)),
        nt.dynamic_rebalance(
            universe=[nt.stock_asset("ASSET_1"), nt.stock_asset("ASSET_2"), nt.stock_asset("ASSET_3")],
            pipeline=[
                nt.filter(
                    (nt.Fundamental(nt.CANDIDATE, "freeCashFlow") > nt.Value(0))
                    & (nt.CompoundAnnualGrowthRate(nt.CANDIDATE, "totalRevenue", 3) > nt.Value(5))
                    & (nt.Price(nt.CANDIDATE) > nt.SMA(nt.CANDIDATE, 50))
                ),
                nt.select_top(nt.PriceRateOfChange(nt.CANDIDATE, 60), 2),
            ],
            weight_indicator=nt.Value(1),
            limit=2,
            deployment_percent=nt.Value(100),
        ),
    ),
], initial_value=10000)
```

Worked Example 2 (MACD + Valuation + Portfolio Drawdown Brake):
```python
import nexustrade as nt

book = nt.portfolio("MACD Value Guard", [
    nt.strategy(
        "Enter Value Uptrend",
        (nt.MovingAverageConvergenceDivergence("ASSET_1", 12, 26, 9, line="histogram") > nt.Value(0))
        & (nt.Fundamental("ASSET_1", "peRatioTTM") < nt.Value(35))
        & (nt.Index("SPX") > nt.IndicatorSimpleMovingAverage(nt.Index("SPX"), 200))
        & (nt.PositionValue("ASSET_1") <= nt.Value(0)),
        nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power"),
    ),
    nt.strategy(
        "Portfolio Drawdown Circuit Breaker",
        (nt.PortfolioValue() < nt.Multiply(nt.InitialValue(), nt.Value(0.92))) & (nt.PositionValue("ASSET_1") > nt.Value(0)),
        nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position"),
    ),
], initial_value=10000)
```
Rules: Use ONLY the masked symbols listed below (`ASSET_1`..`ASSET_K`). Daily bars; signals evaluate at close and fill next open with 5 bps slippage. No options, shorting, loops, or imports other than `nexustrade`."""


SDK_SPEC_MINUTE = """Write concise Python using the NexusTrade SDK (`import nexustrade as nt`) that assigns your 1-Minute intraday strategy portfolio to `book = nt.portfolio(...)`. Output ONLY a ```python ... ``` code block.

SDK API (1-Minute regular-session OHLCV subset — stdlib-only, valid by construction):
- Portfolio & rules:
  `book = nt.portfolio("Name", [nt.strategy("Rule", condition, action), ...], initial_value=10000)`
- Actions:
  - `nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power" | "percent of portfolio")` (`amount` MUST be a plain number like `100` or `50`, NEVER `nt.Value(100)`)
  - `nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position" | "percent of portfolio")` (`amount` MUST be a plain number like `100` or `50`, NEVER `nt.Value(100)`)
  - `nt.dynamic_rebalance(universe=[nt.stock_asset("ASSET_1"), ...], pipeline=[nt.filter(...), nt.select_top(..., limit)], weight_indicator=..., limit=k, deployment_percent=nt.Value(100))` (`deployment_percent` takes `nt.Value(...)`)
- Conditions: `nt.always()`, `&`, `|`, `>`, `>=`, `<`, `<=`, `==`, `!=` on indicators.
- Intraday & technical indicators (lengths in minutes; pass `"TradingMinute"`):
  - Session clock: `nt.MinutesAfterOpen()` (0 at 09:30 ET), `nt.MinutesUntilClose()` (390 at 09:30 ET, 1 at 15:59 ET), `nt.MinutesSinceOrder(a, "Buy"|"Sell")`, `nt.DaysSinceOrder(a, "Buy"|"Sell")`
  - Price & VWAP: `nt.Price(a)`, `nt.VWAP(a)` (daily-reset intraday VWAP), `nt.OpeningPrice(a)`, `nt.Volume(a)`
  - Technicals: `nt.SMA(a, length, "TradingMinute")`, `nt.EMA(a, length, "TradingMinute")`, `nt.RSI(a, length, "TradingMinute")`, `nt.PriceRateOfChange(a, length, "TradingMinute")`, `nt.BollingerBand(a, length, "TradingMinute", num_standard_deviations=2)`, `nt.AverageTrueRange(a, length, "TradingMinute")`, `nt.PriceStdDev(a, length, "TradingMinute")`
  - Arithmetic & cross: `nt.Value(x)`, `nt.Plus`, `nt.Minus`, `nt.Multiply`, `nt.Divide`, `nt.CrossAbove`, `nt.CrossBelow`, `nt.IndicatorWindowAgo(ind, length, "TradingMinute")`
  - Position state: `nt.PositionValue(a)`, `nt.PositionPercentChange(a)`, `nt.PortfolioValue()`, `nt.BuyingPower()`

Example:
```python
import nexustrade as nt

book = nt.portfolio("Intraday VWAP Trend", [
    nt.strategy(
        "Enter above VWAP",
        (nt.MinutesAfterOpen() >= nt.Value(15))
        & (nt.MinutesUntilClose() > nt.Value(30))
        & (nt.Price("ASSET_1") > nt.VWAP("ASSET_1"))
        & (nt.PositionValue("ASSET_1") <= nt.Value(0)),
        nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power"),
    ),
    nt.strategy(
        "Flatten before close",
        (nt.MinutesUntilClose() <= nt.Value(10)) & (nt.PositionValue("ASSET_1") > nt.Value(0)),
        nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position"),
    ),
], initial_value=10000)
```
Rules: Use ONLY the masked symbols listed below (`ASSET_1`..`ASSET_K`). 1-minute bars; signals evaluate at minute close and fill next minute open with 5 bps slippage. No options, shorting, loops, or imports other than `nexustrade`."""


_ALLOWED_NT_CALLABLES: Dict[str, Any] = {
    name: getattr(nt, name)
    for name in (
        "portfolio", "strategy", "stock_asset", "crypto_asset", "buy", "sell", "dynamic_rebalance",
        "always", "filter", "select_top", "select_percentile",
        "Value", "Price", "OpeningPrice", "PreviousClosingPrice", "Volume", "VWAP",
        "SMA", "EMA", "RSI", "PriceRateOfChange", "BollingerBand",
        "AverageTrueRange", "PriceStdDev", "PriceStandardDeviation",
        "MaxDrawdown", "MaximumPrice", "MinimumPrice",
        "MovingAverageConvergenceDivergence", "MACD",
        "CrossAbove", "CrossBelow", "Plus", "Minus", "Multiply", "Divide",
        "IndicatorWindowAgo", "IndicatorSimpleMovingAverage",
        "PositionValue", "PositionPercentChange", "PositionEntryPrice", "PositionMaxDrawdown",
        "PortfolioValue", "InitialValue", "BuyingPower",
        "DaysSinceOrder", "DaysSinceStrategyFired", "NewTradingWeek",
        "MinutesAfterOpen", "MinutesUntilClose", "MinutesSinceOrder",
        "Index", "Fundamental", "CompoundAnnualGrowthRate", "CAGR", "StockReport",
    )
    if hasattr(nt, name)
}
_ALLOWED_NT_CONSTANTS: Dict[str, Any] = {
    "CANDIDATE": nt.CANDIDATE,
}
_ALLOWED_NT_ALL = set(_ALLOWED_NT_CALLABLES.keys()) | set(_ALLOWED_NT_CONSTANTS.keys())

_NT_MODULE_SENTINEL = object()
_MAX_AST_NODES = 4000
_MAX_STATEMENTS = 250
_MAX_COLLECTION_LEN = 64
_MAX_NUMERIC_ABS = 1e14
_MAX_STR_LEN = 256
_MAX_RECURSION_DEPTH = 40

_BINOPS = {
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_CMPOPS = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def extract_python_code(text: str) -> str:
    raw = text.strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return raw


def _check_scalar_bounds(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, float)):
        if abs(val) > _MAX_NUMERIC_ABS:
            raise ValueError(f"Numeric literal out of bounds (|val| > {_MAX_NUMERIC_ABS:g})")
        return val
    if isinstance(val, str):
        if len(val) > _MAX_STR_LEN:
            raise ValueError(f"String literal too long ({len(val)} > {_MAX_STR_LEN})")
        return val
    raise ValueError(f"Unsupported literal type: {type(val).__name__}")


def _eval_expr(node: ast.AST, env: Dict[str, Any], depth: int = 0) -> Any:
    if depth > _MAX_RECURSION_DEPTH:
        raise ValueError("Expression nesting depth exceeded")

    if isinstance(node, ast.Constant):
        return _check_scalar_bounds(node.value)

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unbound name '{node.id}'")
        return env[node.id]

    if isinstance(node, ast.Attribute):
        # Strictly allow ONLY `<nt_alias>.<whitelisted_member>` — never arbitrary object attributes!
        if not isinstance(node.value, ast.Name):
            raise ValueError("Arbitrary attribute traversal is disallowed")
        base_obj = env.get(node.value.id)
        if base_obj is not _NT_MODULE_SENTINEL:
            raise ValueError(f"Attribute access only allowed on nexustrade module, not '{node.value.id}'")
        attr = node.attr
        if attr in _ALLOWED_NT_CALLABLES:
            return _ALLOWED_NT_CALLABLES[attr]
        if attr in _ALLOWED_NT_CONSTANTS:
            return _ALLOWED_NT_CONSTANTS[attr]
        raise ValueError(f"SDK attribute '{attr}' is not in the allowed OHLC subset")

    if isinstance(node, ast.List):
        if len(node.elts) > _MAX_COLLECTION_LEN:
            raise ValueError("List literal too large")
        return [_eval_expr(e, env, depth + 1) for e in node.elts]

    if isinstance(node, ast.Tuple):
        if len(node.elts) > _MAX_COLLECTION_LEN:
            raise ValueError("Tuple literal too large")
        return tuple(_eval_expr(e, env, depth + 1) for e in node.elts)

    if isinstance(node, ast.Dict):
        if len(node.keys) > _MAX_COLLECTION_LEN:
            raise ValueError("Dict literal too large")
        out: Dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                raise ValueError("Dict unpacking (**d) is disallowed")
            k = _eval_expr(k_node, env, depth + 1)
            if not isinstance(k, (str, int, float)):
                raise ValueError("Dict keys must be str or number")
            out[k] = _eval_expr(v_node, env, depth + 1)
        return out

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            val = _eval_expr(node.operand, env, depth + 1)
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError("Unary '-' only allowed on numbers")
            return _check_scalar_bounds(-val)
        if isinstance(node.op, ast.UAdd):
            val = _eval_expr(node.operand, env, depth + 1)
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError("Unary '+' only allowed on numbers")
            return _check_scalar_bounds(+val)
        raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BINOPS:
            raise ValueError(f"Disallowed binary operator: {op_type.__name__}")
        lhs = _eval_expr(node.left, env, depth + 1)
        rhs = _eval_expr(node.right, env, depth + 1)
        # Prevent huge string/list repetition DoS like `'a' * 10**9`
        if isinstance(lhs, (str, list, tuple)) or isinstance(rhs, (str, list, tuple)):
            raise ValueError("Sequence arithmetic is disallowed")
        res = _BINOPS[op_type](lhs, rhs)
        if isinstance(res, (int, float)) and not isinstance(res, bool):
            _check_scalar_bounds(res)
        return res

    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Chained comparisons are disallowed; use explicit & conditions")
        op_type = type(node.ops[0])
        if op_type not in _CMPOPS:
            raise ValueError(f"Disallowed comparison operator: {op_type.__name__}")
        lhs = _eval_expr(node.left, env, depth + 1)
        rhs = _eval_expr(node.comparators[0], env, depth + 1)
        return _CMPOPS[op_type](lhs, rhs)

    if isinstance(node, ast.Call):
        fn = _eval_expr(node.func, env, depth + 1)
        if fn not in _ALLOWED_NT_CALLABLES.values():
            raise ValueError("Only whitelisted nexustrade SDK functions may be called")
        args = []
        for a in node.args:
            if isinstance(a, ast.Starred):
                raise ValueError("Starred *args unpacking is disallowed")
            args.append(_eval_expr(a, env, depth + 1))
        kwargs: Dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise ValueError("Keyword **kwargs unpacking is disallowed")
            kwargs[kw.arg] = _eval_expr(kw.value, env, depth + 1)
        return fn(*args, **kwargs)

    raise ValueError(f"Disallowed Python syntax node: {type(node).__name__}")


_SIDECAR_ONLY_SYMBOLS = frozenset({"Index", "Fundamental", "CompoundAnnualGrowthRate", "CAGR", "StockReport"})


def _check_no_sidecar_calls(tree: ast.AST) -> Optional[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _SIDECAR_ONLY_SYMBOLS:
            return f"Indicator 'nt.{node.attr}' is disabled in OHLC-only mode (no sidecar data loaded)"
        if isinstance(node, ast.ImportFrom) and node.module == "nexustrade":
            for alias in node.names:
                if alias.name in _SIDECAR_ONLY_SYMBOLS:
                    return f"Indicator '{alias.name}' is disabled in OHLC-only mode (no sidecar data loaded)"
    return None


def compile_nt_sdk_to_portfolio_dict(
    code_or_response: str,
    *,
    max_ast_nodes: Optional[int] = None,
    max_statements: Optional[int] = None,
    disallow_sidecars: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Safely interprets NexusTrade Python SDK code via pure AST walking (ZERO exec/eval).
    Returns (portfolio_dict, error_message).
    """
    node_cap = _MAX_AST_NODES if max_ast_nodes is None else int(max_ast_nodes)
    stmt_cap = _MAX_STATEMENTS if max_statements is None else int(max_statements)

    code = extract_python_code(code_or_response)
    if not code:
        return None, "Empty SDK code"
    if len(code) > 20_000:
        return None, "SDK code exceeds 20KB limit"

    try:
        tree = ast.parse(code, mode="exec")
    except Exception as exc:
        return None, f"SDK syntax error: {exc}"

    nodes = list(ast.walk(tree))
    if len(nodes) > node_cap:
        return None, f"SDK script too large ({len(nodes)} AST nodes, max {node_cap})"
    if len(tree.body) > stmt_cap:
        return None, f"Too many statements ({len(tree.body)} > {stmt_cap})"
    if disallow_sidecars:
        sc_err = _check_no_sidecar_calls(tree)
        if sc_err is not None:
            return None, sc_err

    env: Dict[str, Any] = {"nt": _NT_MODULE_SENTINEL, "nexustrade": _NT_MODULE_SENTINEL}
    bound_order = []

    try:
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name != "nexustrade":
                        raise ValueError(f"Only 'import nexustrade' is allowed (got '{alias.name}')")
                    env[alias.asname or alias.name] = _NT_MODULE_SENTINEL
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.module != "nexustrade":
                    raise ValueError(f"Only 'from nexustrade import ...' is allowed (got '{stmt.module}')")
                for alias in stmt.names:
                    if alias.name == "*":
                        raise ValueError("Wildcard import is disallowed")
                    if alias.name not in _ALLOWED_NT_ALL:
                        raise ValueError(f"Import '{alias.name}' is not in the allowed OHLC SDK subset")
                    target_name = alias.asname or alias.name
                    env[target_name] = (
                        _ALLOWED_NT_CALLABLES[alias.name]
                        if alias.name in _ALLOWED_NT_CALLABLES
                        else _ALLOWED_NT_CONSTANTS[alias.name]
                    )
            elif isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise ValueError("Only simple variable assignments (name = expr) are allowed")
                var_name = stmt.targets[0].id
                if var_name.startswith("_"):
                    raise ValueError(f"Private/dunder variable name '{var_name}' is disallowed")
                val = _eval_expr(stmt.value, env)
                env[var_name] = val
                bound_order.append(var_name)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                # Allow top-level docstring literal
                continue
            else:
                raise ValueError(f"Disallowed statement type: {type(stmt).__name__}")
    except Exception as exc:
        return None, f"SDK interpreter error: {exc}"

    for candidate_name in ("book", "portfolio_spec", "spec", "result", "p"):
        val = env.get(candidate_name)
        if isinstance(val, dict) and isinstance(val.get("strategies"), list):
            return val, None

    for var_name in reversed(bound_order):
        val = env.get(var_name)
        if isinstance(val, dict) and isinstance(val.get("strategies"), list):
            return val, None

    return None, "SDK script did not assign a NexusTrade portfolio dict to 'book'"


def compile_nt_sdk_isolated(
    code_or_response: str,
    *,
    timeout_sec: float = 5.0,
    mem_limit_mb: int = 512,
    max_ast_nodes: Optional[int] = None,
    max_statements: Optional[int] = None,
    disallow_sidecars: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Defense-in-depth wrapper: runs the zero-exec AST interpreter inside a fresh
    lightweight stdlib-only Python subprocess (NEVER imports torch/pandas/numpy)
    with strict wall-clock timeout and Linux RLIMIT_AS memory cap.
    """
    import json as _json
    import subprocess as _subprocess

    node_cap = _MAX_AST_NODES if max_ast_nodes is None else int(max_ast_nodes)
    stmt_cap = _MAX_STATEMENTS if max_statements is None else int(max_statements)

    here = Path(__file__).resolve().parent
    extra_paths = [
        str(here),
        str(here.parent / "vendor" / "nexustrade_sdk"),
        str(here.parent.parent / "eval_bundle" / "vendor" / "nexustrade_sdk"),
    ]
    for p in sys.path[:6]:
        if p and p not in extra_paths:
            extra_paths.append(p)
    helper = (
        "import json, resource, sys; "
        f"sys.path[:0] = {extra_paths!r}; "
        f"lim = {int(mem_limit_mb) * 1024 * 1024}; "
        "exec_lim = None\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))\n"
        "except (ValueError, OSError):\n"
        "    pass\n"
        "from ntSdkAdapter import compile_nt_sdk_to_portfolio_dict\n"
        "code = sys.stdin.read()\n"
        f"pdict, err = compile_nt_sdk_to_portfolio_dict(code, max_ast_nodes={node_cap}, max_statements={stmt_cap}, disallow_sidecars={bool(disallow_sidecars)!r})\n"
        "sys.stdout.write(json.dumps({'portfolio': pdict, 'error': err}))\n"
    )
    try:
        proc = _subprocess.run(
            [sys.executable, "-c", helper],
            input=code_or_response,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
    except _subprocess.TimeoutExpired:
        return None, f"SDK compilation timed out after {timeout_sec:.1f}s"
    if proc.returncode != 0:
        stderr_short = (proc.stderr or "").strip().splitlines()[-1:] or [""]
        return None, f"SDK isolated worker exited abnormally (code={proc.returncode}): {stderr_short[0][:120]}"
    try:
        payload = _json.loads(proc.stdout)
        return payload.get("portfolio"), payload.get("error")
    except Exception as exc:
        return None, f"SDK isolated worker decode error: {exc}"
