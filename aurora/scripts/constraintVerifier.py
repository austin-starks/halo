#!/usr/bin/env python3
"""
Deterministic compiled-JSON constraint verifier for NexusTrade SDK portfolios.

Inspects the typed NexusTrade Portfolio JSON (`spec`) produced by `compile_nt_sdk_isolated`
(never raw Python regexes) so comments or dead code cannot fake compliance.
"""
from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple


def _walk_nodes(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_nodes(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_nodes(v)


def _collect_indicator_types(obj: Any) -> Set[str]:
    return {str(n["type"]) for n in _walk_nodes(obj) if "type" in n}


def _iter_actions(st: Any) -> List[Dict[str, Any]]:
    if not isinstance(st, dict):
        return []
    act = st.get("action")
    if isinstance(act, dict):
        return [act]
    if isinstance(act, list):
        return [a for a in act if isinstance(a, dict)]
    return []


def _collect_action_types(spec: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for st in spec.get("strategies") or []:
        for act in _iter_actions(st):
            if "type" in act:
                out.add(str(act["type"]))
    return out


def _has_stop_loss_rule(spec: Dict[str, Any]) -> bool:
    """Checks for a Sell strategy gated by PositionMaxDrawdown or negative PositionPercentChange."""
    for st in spec.get("strategies") or []:
        if not any(act.get("type") == "Sell" for act in _iter_actions(st)):
            continue
        cond = st.get("condition") or {}
        for node in _walk_nodes(cond):
            if node.get("type") == "PositionMaxDrawdown":
                return True
            if node.get("type") == "Base":
                lhs = node.get("lhs") or {}
                rhs = node.get("rhs") or {}
                comp = str(node.get("comparison", ""))
                # PositionPercentChange <= -0.05 (or < -0.05 or < 0)
                if lhs.get("type") == "PositionPercentChange" and rhs.get("type") == "Value":
                    val = float(rhs.get("value", 0.0))
                    if comp in ("lessThan", "lessThanOrEqual") and val <= 0.0:
                        return True
                # -0.05 >= PositionPercentChange
                if rhs.get("type") == "PositionPercentChange" and lhs.get("type") == "Value":
                    val = float(lhs.get("value", 0.0))
                    if comp in ("greaterThan", "greaterThanOrEqual") and val <= 0.0:
                        return True
    return False


def _has_take_profit_rule(spec: Dict[str, Any]) -> bool:
    """Checks for a Sell strategy gated by positive PositionPercentChange."""
    for st in spec.get("strategies") or []:
        if not any(act.get("type") == "Sell" for act in _iter_actions(st)):
            continue
        cond = st.get("condition") or {}
        for node in _walk_nodes(cond):
            if node.get("type") == "Base":
                lhs = node.get("lhs") or {}
                rhs = node.get("rhs") or {}
                comp = str(node.get("comparison", ""))
                if lhs.get("type") == "PositionPercentChange" and rhs.get("type") == "Value":
                    val = float(rhs.get("value", 0.0))
                    if comp in ("greaterThan", "greaterThanOrEqual") and val > 0.0:
                        return True
                if rhs.get("type") == "PositionPercentChange" and lhs.get("type") == "Value":
                    val = float(lhs.get("value", 0.0))
                    if comp in ("lessThan", "lessThanOrEqual") and val > 0.0:
                        return True
    return False


def _has_eod_flatten_rule(spec: Dict[str, Any]) -> bool:
    """Checks for a Sell strategy gated by MinutesUntilClose."""
    for st in spec.get("strategies") or []:
        if not any(act.get("type") == "Sell" for act in _iter_actions(st)):
            continue
        if "MinutesUntilClose" in _collect_indicator_types(st.get("condition") or {}):
            return True
    return False


def _allocated_symbols(spec: Dict[str, Any]) -> Set[str]:
    """Collects all symbols targeted by Buy, Sell, Rebalance, or DynamicRebalance actions."""
    syms: Set[str] = set()
    for st in spec.get("strategies") or []:
        for act in _iter_actions(st):
            atype = act.get("type")
            if atype in ("Buy", "Sell"):
                ta = act.get("targetAsset") or {}
                if isinstance(ta, dict) and ta.get("symbol"):
                    syms.add(str(ta["symbol"]))
                for item in act.get("targetAssets") or []:
                    if isinstance(item, dict) and item.get("symbol"):
                        syms.add(str(item["symbol"]))
            elif atype == "DynamicRebalance":
                for item in act.get("universe") or []:
                    if isinstance(item, dict) and item.get("symbol"):
                        syms.add(str(item["symbol"]))
                for item in act.get("allocations") or []:
                    if isinstance(item, dict) and item.get("symbol"):
                        syms.add(str(item["symbol"]))
            elif atype == "Rebalance":
                for item in act.get("allocations") or []:
                    if isinstance(item, dict) and item.get("symbol"):
                        syms.add(str(item["symbol"]))
    return syms


_KNOWN_CONSTRAINT_KEYS = {
    "require_indicators_all",
    "require_distinct_ema_lengths",
    "require_actions",
    "forbid_actions",
    "require_stop_loss",
    "require_take_profit",
    "require_eod_flatten",
    "require_cooldown",
    "require_rebalance_limit",
    "require_initial_value",
    "forbid_symbols",
    "require_fundamental_metrics",
    "require_index_metrics",
    "require_stock_report",
    "require_portfolio_drawdown_brake",
}


def verify_prompt_constraints(
    spec: Dict[str, Any],
    constraints: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """
    Deterministic check of explicit user constraints on a compiled NexusTrade portfolio JSON `spec`.
    Returns `(True, [])` when all constraints pass, or `(False, [violation, ...])`.
    """
    if not constraints:
        return True, []

    unknown = sorted(set(constraints.keys()) - _KNOWN_CONSTRAINT_KEYS)
    if unknown:
        raise ValueError(f"Unknown constraint key(s) in prompt constraints: {unknown}")

    violations: List[str] = []
    all_types = _collect_indicator_types(spec)
    act_types = _collect_action_types(spec)

    # 1. Required indicators (each entry is a type str or list[str] of acceptable aliases)
    for req in constraints.get("require_indicators_all") or []:
        if isinstance(req, (list, tuple)):
            if not any(t in all_types for t in req):
                violations.append(f"missing_any_indicator:{'|'.join(req)}")
        else:
            if req not in all_types:
                violations.append(f"missing_indicator:{req}")

    # 2. Distinct EMA lengths (for fast/slow EMA crossover)
    min_ema = constraints.get("require_distinct_ema_lengths")
    if min_ema is not None:
        ema_lens = {
            int((n.get("window") or {}).get("length"))
            for n in _walk_nodes(spec)
            if n.get("type") == "ExponentialMovingAverage" and (n.get("window") or {}).get("length") is not None
        }
        if len(ema_lens) < int(min_ema):
            violations.append(f"need_distinct_ema_lengths>={min_ema}:got_{sorted(ema_lens)}")

    # 3. Required & forbidden action types
    for req_a in constraints.get("require_actions") or []:
        if req_a not in act_types:
            violations.append(f"missing_action:{req_a}")
    for forb_a in constraints.get("forbid_actions") or []:
        if forb_a in act_types:
            violations.append(f"forbidden_action:{forb_a}")

    # 4. Stop-loss / take-profit / EOD flatten / cooldown
    if constraints.get("require_stop_loss") and not _has_stop_loss_rule(spec):
        violations.append("missing_stop_loss_sell_rule")
    if constraints.get("require_take_profit") and not _has_take_profit_rule(spec):
        violations.append("missing_take_profit_sell_rule")
    if constraints.get("require_eod_flatten") and not _has_eod_flatten_rule(spec):
        violations.append("missing_eod_flatten_sell_rule")
    if constraints.get("require_cooldown"):
        if not (all_types & {"DaysSinceOrder", "MinutesSinceOrder", "DaysSinceStrategyFired"}):
            violations.append("missing_cooldown_indicator")

    # 5. DynamicRebalance exact limit
    req_lim = constraints.get("require_rebalance_limit")
    if req_lim is not None:
        matched_lim = any(
            act.get("type") == "DynamicRebalance"
            and int(act.get("limit", -1)) == int(req_lim)
            for st in (spec.get("strategies") or [])
            for act in _iter_actions(st)
        )
        if not matched_lim:
            violations.append(f"missing_dynamic_rebalance_limit:{req_lim}")

    # 6. Exact initial_value
    req_init = constraints.get("require_initial_value")
    if req_init is not None:
        got_init = float(spec.get("initialValue", -1.0))
        if abs(got_init - float(req_init)) > 1e-2:
            violations.append(f"wrong_initial_value:expected_{req_init}_got_{got_init}")

    # 7. Forbidden symbols in Buy / DynamicRebalance allocations (also catch crypto '-USD' suffix)
    forb_syms = set(constraints.get("forbid_symbols") or [])
    if forb_syms:
        forb_expanded = forb_syms | {f"{s}-USD" for s in forb_syms}
        alloc = _allocated_symbols(spec)
        bad = sorted(alloc & forb_expanded)
        if bad:
            violations.append(f"allocated_forbidden_symbols:{','.join(bad)}")

    # 8. Round-2 SEC Fundamental / Index / StockReport / Portfolio Drawdown Brake checks
    req_fmetrics = constraints.get("require_fundamental_metrics") or []
    if req_fmetrics:
        found_fm = {
            str(n.get("metric", ""))
            for n in _walk_nodes(spec)
            if n.get("type") in ("Fundamental", "CompoundAnnualGrowthRate") and n.get("metric")
        }
        for m in req_fmetrics:
            if m not in found_fm:
                violations.append(f"missing_fundamental_metric:{m}")

    req_imetrics = constraints.get("require_index_metrics") or []
    if req_imetrics:
        found_im = {
            str(n.get("metric", "")).upper()
            for n in _walk_nodes(spec)
            if n.get("type") == "Index" and n.get("metric")
        }
        for m in req_imetrics:
            if str(m).upper() not in found_im:
                violations.append(f"missing_index_metric:{str(m).upper()}")

    if constraints.get("require_stock_report") and "StockReport" not in all_types:
        violations.append("missing_indicator:StockReport")

    if constraints.get("require_portfolio_drawdown_brake"):
        # Require an actual comparison node involving BOTH PortfolioValue and InitialValue
        has_brake = False
        for node in _walk_nodes(spec):
            if node.get("type") == "Base":
                sub_types = _collect_indicator_types(node)
                if "PortfolioValue" in sub_types and "InitialValue" in sub_types:
                    has_brake = True
                    break
        if not has_brake:
            violations.append("missing_portfolio_drawdown_brake")

    return len(violations) == 0, violations


def _run_self_test() -> int:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ntSdkAdapter import compile_nt_sdk_isolated

    # Test 1: RSI + stop-loss + no dynamic_rebalance
    c1 = {
        "require_indicators_all": ["RelativeStrengthIndex"],
        "require_stop_loss": True,
        "require_actions": ["Buy", "Sell"],
        "forbid_actions": ["DynamicRebalance"],
    }
    good1, _ = compile_nt_sdk_isolated("""import nexustrade as nt
book = nt.portfolio("RSI SL", [
    nt.strategy("Buy", nt.RSI("ASSET_1", 14) < nt.Value(35), nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power")),
    nt.strategy("SL", nt.PositionPercentChange("ASSET_1") <= nt.Value(-6.0), nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position")),
], initial_value=10000)""")
    bad1, _ = compile_nt_sdk_isolated("""import nexustrade as nt
# RSI stop-loss comment trap — actually emits SMA dynamic rebalance!
book = nt.portfolio("Sneaky", [
    nt.strategy("Rebal", nt.NewTradingWeek() == nt.Value(1), nt.dynamic_rebalance(
        universe=[nt.stock_asset("ASSET_1"), nt.stock_asset("ASSET_2")],
        pipeline=[nt.filter(nt.Price(nt.CANDIDATE) > nt.SMA(nt.CANDIDATE, 50)), nt.select_top(nt.PriceRateOfChange(nt.CANDIDATE, 20), 1)],
        weight_indicator=nt.Value(1), limit=1, deployment_percent=nt.Value(100),
    )),
], initial_value=10000)""")
    ok, v = verify_prompt_constraints(good1, c1)
    assert ok and not v, f"good1 failed: {v}"
    ok, v = verify_prompt_constraints(bad1, c1)
    assert not ok and "missing_indicator:RelativeStrengthIndex" in v and "forbidden_action:DynamicRebalance" in v, f"bad1 missed: {v}"

    # Test 2: EMA crossover + TP + SL + custom capital + forbidden symbol
    c2 = {
        "require_distinct_ema_lengths": 2,
        "require_stop_loss": True,
        "require_take_profit": True,
        "require_initial_value": 25000,
        "forbid_symbols": ["ASSET_3"],
    }
    good2, _ = compile_nt_sdk_isolated("""import nexustrade as nt
book = nt.portfolio("EMA", [
    nt.strategy("Buy", nt.EMA("ASSET_1", 12) > nt.EMA("ASSET_1", 26), nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power")),
    nt.strategy("SL", nt.PositionPercentChange("ASSET_1") <= nt.Value(-5.0), nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position")),
    nt.strategy("TP", nt.PositionPercentChange("ASSET_1") >= nt.Value(15.0), nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position")),
], initial_value=25000)""")
    bad2, _ = compile_nt_sdk_isolated("""import nexustrade as nt
book = nt.portfolio("EMA bad", [
    nt.strategy("Buy", nt.EMA("ASSET_1", 20) > nt.Price("ASSET_1"), nt.buy(nt.stock_asset("ASSET_3"), 100, allocation_type="percent of buying power")),
    nt.strategy("SL", nt.PositionPercentChange("ASSET_3") <= nt.Value(-5.0), nt.sell(nt.stock_asset("ASSET_3"), 100, allocation_type="percent of position")),
], initial_value=10000)""")
    ok, v = verify_prompt_constraints(good2, c2)
    assert ok and not v, f"good2 failed: {v}"
    ok, v = verify_prompt_constraints(bad2, c2)
    assert not ok and any("ema" in x for x in v) and "missing_take_profit_sell_rule" in v and "allocated_forbidden_symbols:ASSET_3" in v and any("initial_value" in x for x in v), f"bad2 missed: {v}"

    # Test 3: DynamicRebalance limit=2 + NewTradingWeek + ROC
    c3 = {
        "require_actions": ["DynamicRebalance"],
        "require_rebalance_limit": 2,
        "require_indicators_all": ["NewTradingWeek", "PriceRateOfChange"],
    }
    good3, _ = compile_nt_sdk_isolated("""import nexustrade as nt
book = nt.portfolio("Dyn2", [
    nt.strategy("W", nt.NewTradingWeek() == nt.Value(1), nt.dynamic_rebalance(
        universe=[nt.stock_asset("ASSET_1"), nt.stock_asset("ASSET_2"), nt.stock_asset("ASSET_3")],
        pipeline=[nt.select_top(nt.PriceRateOfChange(nt.CANDIDATE, 20), 2)],
        weight_indicator=nt.Value(1), limit=2, deployment_percent=nt.Value(100),
    )),
], initial_value=10000)""")
    ok, v = verify_prompt_constraints(good3, c3)
    assert ok and not v, f"good3 failed: {v}"

    # Test 4: 1-Minute VWAP + RSI + cooldown + EOD flatten
    c4 = {
        "require_indicators_all": ["VWAP", "RelativeStrengthIndex"],
        "require_cooldown": True,
        "require_eod_flatten": True,
        "forbid_actions": ["DynamicRebalance"],
    }
    good4, _ = compile_nt_sdk_isolated("""import nexustrade as nt
book = nt.portfolio("Min", [
    nt.strategy("Buy", (nt.Price("ASSET_1") > nt.VWAP("ASSET_1")) & (nt.RSI("ASSET_1", 14, "TradingMinute") < nt.Value(45)) & (nt.MinutesSinceOrder("ASSET_1", "Sell") >= nt.Value(15)), nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power")),
    nt.strategy("EOD", nt.MinutesUntilClose() <= nt.Value(10), nt.sell(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of position")),
], initial_value=10000)""")
    ok, v = verify_prompt_constraints(good4, c4)
    assert ok and not v, f"good4 failed: {v}"

    # Test 5: Round-2 SEC Fundamental + Index(VIX) + Portfolio Drawdown Brake + StockReport
    c5 = {
        "require_fundamental_metrics": ["freeCashFlow", "totalRevenue"],
        "require_index_metrics": ["VIX"],
        "require_stock_report": True,
        "require_portfolio_drawdown_brake": True,
    }
    good5, _ = compile_nt_sdk_isolated("""import nexustrade as nt
book = nt.portfolio("R2", [
    nt.strategy(
        "Rot",
        (nt.Index("VIX") < nt.Value(28)) & (nt.PortfolioValue() > nt.Multiply(nt.InitialValue(), nt.Value(0.90))),
        nt.dynamic_rebalance(
            universe=[nt.stock_asset("ASSET_1"), nt.stock_asset("ASSET_2")],
            pipeline=[
                nt.filter((nt.StockReport(nt.CANDIDATE) >= nt.Value(3.5)) & (nt.Fundamental(nt.CANDIDATE, "freeCashFlow") > nt.Value(0))),
                nt.select_top(nt.CompoundAnnualGrowthRate(nt.CANDIDATE, "totalRevenue", 3), 1),
            ],
            weight_indicator=nt.Value(1), limit=1, deployment_percent=nt.Value(100),
        ),
    ),
], initial_value=25000)""")
    bad5, _ = compile_nt_sdk_isolated("""import nexustrade as nt
# VIX freeCashFlow StockReport comment trap
book = nt.portfolio("R2 bad", [
    nt.strategy("B", nt.Price("ASSET_1") > nt.SMA("ASSET_1", 50), nt.buy(nt.stock_asset("ASSET_1"), 100, allocation_type="percent of buying power")),
], initial_value=25000)""")
    ok, v = verify_prompt_constraints(good5, c5)
    assert ok and not v, f"good5 failed: {v}"
    ok, v = verify_prompt_constraints(bad5, c5)
    assert (
        not ok
        and "missing_fundamental_metric:freeCashFlow" in v
        and "missing_index_metric:VIX" in v
        and "missing_indicator:StockReport" in v
        and "missing_portfolio_drawdown_brake" in v
    ), f"bad5 missed: {v}"

    print("ALL 5 constraintVerifier SELF-TESTS PASSED (incl. Round-2 Fundamental/Index/StockReport/Portfolio-Brake + comment-traps)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_self_test())
