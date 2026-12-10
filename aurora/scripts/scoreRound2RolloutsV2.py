#!/usr/bin/env python3
"""
Round-2 V2 Rollout Scorer (Uncapped Principled Reward, Zero Anti-B&H Rule,
365-Day Crypto Routing, Contract+Kind-Only Executor Reward, Halo 1.3.0 Schema).

Reward Contract (ZERO arbitrary clips, ZERO drawdown cliffs, ZERO anti-B&H rule):
  - Valid active strategies: true uncapped `uncapped_v2` multi-window score:
      window_score = 0.50 * asinh(effective_sortino / 2.0)
                   + 0.35 * asinh(alpha_pct / 25.0)
                   + 0.15 * (1.0 - 2.0 * abs_dd / 100.0)
      aggregate    = mean(window_scores) - 0.15 * std(window_scores)
    (No -0.45 floor! If Buy-and-Hold is best on a basket, it scores its real value.)
  - Failure penalties sit strictly below valid active strategies:
      * Dead cash (0 trades or >95% avg cash): -2.00
      * Constraint violation:                  -2.25
      * Runtime backtest error:                -2.50
      * Compile / AST / disallowed-symbol err: -2.75
  - Executor guard rows (stratified 50/50 actions vs finalAnswer, NO tool_overlap):
      * Contract failure:          -1.00
      * Contract OK + wrong kind:   0.00
      * Contract OK + right kind:  +1.00
  - Halo 1.3.0 Offline GRPO Schema:
      * `completions` emitted strictly as `List[List[dict]]` (`[{"role": "assistant", "content": c}]`)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ROOT / "vendor" / "nexustrade_sdk"))

import ntSdkAdapter as nt  # noqa: E402
from constraintVerifier import verify_prompt_constraints  # noqa: E402
from gradeSemanticAlignmentNebius import (  # noqa: E402
    DEFAULT_MODEL as NEBIUS_EXEC_MODEL,
    EXEC_ALIGNMENT_PROMPT,
    _call_nebius,
    _format_exec_context,
    _load_nebius_key,
)
from hfEvalProbe import _grade_executor_turn  # noqa: E402
from simpleBacktester import PriceStore, run_multi_window_backtest  # noqa: E402

R2_DIR = ROOT / "data" / "round2"
MULTI_OHLC = R2_DIR / "multi_regime_daily_ohlcv_r2.parquet"
CRYPTO_OHLC = R2_DIR / "crypto_daily_ohlcv_r2.parquet"

DEAD_PENALTY = -2.00
CONSTRAINT_PENALTY = -2.25
RUNTIME_PENALTY = -2.50
COMPILE_PENALTY = -2.75


def _extract_sdk_indicators(code: str) -> List[str]:
    import re
    return re.findall(
        r"\bnt\.(SMA|EMA|RSI|PriceRateOfChange|MovingAverageConvergenceDivergence|BollingerBand|"
        r"AverageTrueRange|PriceStdDev|MaxDrawdown|MaximumPrice|MinimumPrice|CrossAbove|CrossBelow|"
        r"PositionMaxDrawdown|PositionPercentChange|DynamicRebalance|dynamic_rebalance)\b",
        code,
    )


def score_single_completion(
    prompt_row: Dict[str, Any],
    completion: str,
    eq_store: PriceStore,
    cr_store: PriceStore,
    *,
    score_mode: str = "relative_sortino_v3",
    max_ast_nodes: int = 4000,
    max_statements: int = 250,
    nebius_api_key: str | None = None,
    nebius_model: str = NEBIUS_EXEC_MODEL,
) -> Tuple[float, Dict[str, Any]]:
    ttype = prompt_row.get("task_type", "authoring")
    if ttype == "executor_guard":
        g = _grade_executor_turn(prompt_row, completion)
        if not g["contract_ok"]:
            return -1.0, {"valid": False, "kind_match": False, "task_type": ttype}
        if nebius_api_key:
            ctx = _format_exec_context(prompt_row.get("messages") or prompt_row.get("prompt") or [])
            user_text = f"## CONVERSATION CONTEXT (USER REQUEST, PLAN & PRIOR TURNS)\n{ctx}\n\n## CANDIDATE NEXT ACTION\n{completion}"
            obj, _, err = _call_nebius(nebius_api_key, nebius_model, EXEC_ALIGNMENT_PROMPT, user_text, max_tokens=8192)
            if obj is not None:
                sc = max(0.0, min(100.0, float(obj.get("score") if obj.get("score") is not None else (95.0 if obj.get("aligned") else 25.0))))
                rew = round(-0.50 + 1.50 * (sc / 100.0), 4)
                return rew, {
                    "valid": True,
                    "kind_match": bool(g["kind_match"]),
                    "nebius_aligned": bool(obj.get("aligned")),
                    "nebius_score": sc,
                    "task_type": ttype,
                }
        rew = 1.0 if g["kind_match"] else 0.0
        return rew, {"valid": True, "kind_match": bool(g["kind_match"]), "task_type": ttype}

    spec, cerr = nt.compile_nt_sdk_isolated(
        completion,
        max_ast_nodes=max_ast_nodes,
        max_statements=max_statements,
        disallow_sidecars=True,
    )
    if cerr or spec is None:
        return COMPILE_PENALTY, {"valid": False, "error": str(cerr or "compile_err")[:80], "task_type": ttype}

    if ttype == "constraint":
        ok, viols = verify_prompt_constraints(spec, prompt_row.get("constraints", {}))
        if not ok:
            return CONSTRAINT_PENALTY, {
                "valid": False,
                "error": f"constraint:{viols[0][:60]}" if viols else "constraint",
                "task_type": ttype,
            }

    store = cr_store if prompt_row.get("store_kind") == "crypto_365" else eq_store
    mw = run_multi_window_backtest(
        spec,
        store,
        prompt_row["windows"],
        ticker_map=prompt_row["ticker_map"],
        slippage_bps=5.0,
        score_mode=score_mode,
    )
    if not mw["valid"]:
        return RUNTIME_PENALTY, {"valid": False, "error": str(mw.get("error") or "invalid")[:80], "task_type": ttype}

    wins = mw.get("windows") or []
    is_dead = (
        all(abs(float(w.get("score", 0.0)) - DEAD_PENALTY) < 1e-4 for w in wins)
        if wins
        else (abs(float(mw["aggregate_score"]) - DEAD_PENALTY) < 1e-4)
    )
    tim = float(np.mean([(1.0 - float(w.get("avg_cash_fraction", 1.0))) * 100.0 for w in wins])) if wins else 0.0
    trades = float(np.mean([float(w.get("num_trades", 0)) for w in wins])) if wins else 0.0
    alpha = float(mw["mean_alpha_pct"])
    bh_corr = float(mw.get("mean_bh_daily_corr", 0.0))
    bh_diag = bool(tim >= 90.0 and bh_corr >= 0.98)
    inds = sorted(set(_extract_sdk_indicators(completion)))

    if is_dead:
        return DEAD_PENALTY, {
            "valid": True, "is_dead": True, "bh_corr98_diag": bh_diag,
            "tim": round(tim, 1), "trades": round(trades, 1), "alpha": round(alpha, 2),
            "bh_corr": round(bh_corr, 3), "indicators": inds, "task_type": ttype,
        }

    rew = float(mw["aggregate_score"])
    return round(rew, 6), {
        "valid": True, "is_dead": False, "bh_corr98_diag": bh_diag,
        "tim": round(tim, 1), "trades": round(trades, 1), "alpha": round(alpha, 2),
        "sortino": float(mw["mean_sortino"]), "max_dd": float(mw["mean_max_drawdown"]),
        "bh_corr": round(bh_corr, 3), "indicators": inds, "task_type": ttype,
    }


def _pairwise_valid_variance_share(rews: List[float], metas: List[Dict[str, Any]]) -> Tuple[float, float]:
    """Returns (valid_vs_valid_sq_diff_sum, total_sq_diff_sum) for a group's rollouts."""
    n = len(rews)
    vv_sum = 0.0
    tot_sum = 0.0
    for i in range(n):
        vi = bool(metas[i].get("valid")) and not bool(metas[i].get("is_dead"))
        for j in range(i + 1, n):
            vj = bool(metas[j].get("valid")) and not bool(metas[j].get("is_dead"))
            sq = (rews[i] - rews[j]) ** 2
            tot_sum += sq
            if vi and vj:
                vv_sum += sq
    return vv_sum, tot_sum


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts-jsonl", type=Path, required=True)
    parser.add_argument("--rollouts-glob", required=True, help="Glob or path to raw rollout JSONLs with prompt_id + completions[]")
    parser.add_argument("--out-grpo-jsonl", type=Path, required=True)
    parser.add_argument("--out-audit-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--score-mode", default="relative_sortino_v3", choices=["relative_sortino_v3", "uncapped_v2"])
    parser.add_argument("--drop-empty", action="store_true", help="Drop empty completion slots (useful for partial canary checkpoints)")
    parser.add_argument("--max-ast-nodes", type=int, default=4000)
    parser.add_argument("--max-statements", type=int, default=250)
    parser.add_argument("--nebius-exec-judge", action="store_true", help="Grade valid Executor guard rollouts with 100%%-AUC Nebius Kimi-K3.1-Pro Executor-to-Plan Judge ($0 pocket cost)")
    args = parser.parse_args()

    nebius_key = _load_nebius_key() if args.nebius_exec_judge else None
    if nebius_key:
        print(f"[scorer] Nebius Executor-to-Plan Judge ENABLED ({NEBIUS_EXEC_MODEL}, $0 pocket cost)", flush=True)

    eq_store = PriceStore.from_parquet(str(MULTI_OHLC), interval="Day")
    cr_store = PriceStore.from_parquet(str(CRYPTO_OHLC), interval="Day")
    pmap = {r["prompt_id"]: r for r in (json.loads(l) for l in args.prompts_jsonl.read_text().splitlines() if l.strip())}

    raw_files = sorted(Path("/").glob(args.rollouts_glob.lstrip("/"))) if args.rollouts_glob.startswith("/") else sorted(Path(".").glob(args.rollouts_glob))
    raw_rows: List[Dict[str, Any]] = []
    for rf in raw_files:
        for line in rf.read_text().splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))

    grpo_out: List[Dict[str, Any]] = []
    total_c, valid_c, bh_diag_c, dead_c, inv_c, inf_groups = 0, 0, 0, 0, 0, 0
    exec_groups_total, exec_groups_inf = 0, 0
    r3_groups_total, r3_groups_inf = 0, 0
    tims, trades_l, active_rews, group_stds = [], [], [], []
    by_slice: Dict[str, List[int]] = {}
    dead_by_slice: Dict[str, List[int]] = {}
    all_ind_counts: List[int] = []
    unique_inds: set[str] = set()
    top1_metas: List[Dict[str, Any]] = []
    bot1_metas: List[Dict[str, Any]] = []
    vv_var_num, vv_var_den = 0.0, 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r in raw_rows:
            pid = r["prompt_id"]
            prow = pmap.get(pid)
            if not prow:
                continue
            comps: List[str] = [c for c in r["completions"] if (c and c.strip())] if args.drop_empty else list(r["completions"])
            if not comps:
                continue
            scored = list(
                pool.map(
                    lambda c: score_single_completion(
                        prow, c, eq_store, cr_store,
                        score_mode=args.score_mode,
                        max_ast_nodes=args.max_ast_nodes,
                        max_statements=args.max_statements,
                        nebius_api_key=nebius_key,
                    ),
                    comps,
                )
            )
            rews = [s[0] for s in scored]
            metas = [s[1] for s in scored]

            is_exec = prow.get("task_type") == "executor_guard"
            if is_exec:
                exec_groups_total += 1
            else:
                r3_groups_total += 1

            slice_key = (
                "executor_guard"
                if is_exec
                else f"{prow.get('task_type')}_{prow.get('store_kind', 'equity')}"
            )
            by_slice.setdefault(slice_key, [0, 0])
            dead_by_slice.setdefault(slice_key, [0, 0])

            active_pairs = []
            for rew, meta in zip(rews, metas):
                total_c += 1
                by_slice[slice_key][1] += 1
                dead_by_slice[slice_key][1] += 1
                if meta.get("valid"):
                    valid_c += 1
                    by_slice[slice_key][0] += 1
                if meta.get("bh_corr98_diag"):
                    bh_diag_c += 1
                if meta.get("is_dead"):
                    dead_c += 1
                    dead_by_slice[slice_key][0] += 1
                if (not is_exec) and meta.get("valid") and not meta.get("is_dead"):
                    active_rews.append(rew)
                    active_pairs.append((rew, meta))
                    inds = meta.get("indicators") or []
                    all_ind_counts.append(len(inds))
                    unique_inds.update(inds)
                    if rew < DEAD_PENALTY - 1e-6:
                        inv_c += 1
                if "tim" in meta:
                    tims.append(meta["tim"])
                    trades_l.append(meta["trades"])

            if len(active_pairs) >= 2:
                active_pairs.sort(key=lambda x: x[0])
                bot1_metas.append(active_pairs[0][1])
                top1_metas.append(active_pairs[-1][1])

            g_std = float(np.std(rews))
            if g_std > 0.02:
                inf_groups += 1
                group_stds.append(g_std)
                if is_exec:
                    exec_groups_inf += 1
                else:
                    r3_groups_inf += 1
                    vn, vd = _pairwise_valid_variance_share(rews, metas)
                    vv_var_num += vn
                    vv_var_den += vd
                if is_exec:
                    msgs = list(prow["messages"])
                    prompt_msgs = msgs[:-1] if (msgs and msgs[-1].get("role") == "assistant") else msgs
                else:
                    prompt_msgs = [{"role": "user", "content": prow["prompt"]}]
                # Halo 1.3.0 OfflineGRPOTrainer requires completions as List[List[dict]]!
                grpo_out.append({
                    "prompt": prompt_msgs,
                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                    "rewards": rews,
                    "reasoning_effort": "none",
                })

    args.out_grpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_grpo_jsonl.open("w", encoding="utf-8") as f:
        for row in grpo_out:
            f.write(json.dumps(row) + "\n")

    valid_rate = valid_c / max(1, total_c)
    vv_share = vv_var_num / max(1e-12, vv_var_den)

    def _agg_metas(ms: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not ms:
            return None
        return {
            "n": len(ms),
            "bh_corr98_rate": round(sum(1 for m in ms if m.get("bh_corr98_diag")) / len(ms), 4),
            "mean_bh_corr": round(float(np.mean([m.get("bh_corr", 0.0) for m in ms])), 3),
            "mean_tim_pct": round(float(np.mean([m.get("tim", 0.0) for m in ms])), 1),
            "median_trades": round(float(np.median([m.get("trades", 0.0) for m in ms])), 1),
            "mean_alpha_pct": round(float(np.mean([m.get("alpha", 0.0) for m in ms])), 2),
        }

    audit = {
        "score_mode": args.score_mode,
        "max_ast_nodes": args.max_ast_nodes,
        "max_statements": args.max_statements,
        "n_groups_evaluated": r3_groups_total + exec_groups_total,
        "n_informative_groups_kept": inf_groups,
        "informative_group_rate": round(inf_groups / max(1, r3_groups_total + exec_groups_total), 4),
        "role3_informative_groups": f"{r3_groups_inf}/{r3_groups_total} ({100.0*r3_groups_inf/max(1,r3_groups_total):.1f}%)",
        "executor_informative_groups": f"{exec_groups_inf}/{exec_groups_total} ({100.0*exec_groups_inf/max(1,exec_groups_total):.1f}%)",
        "within_group_std_median": round(float(np.median(group_stds)), 4) if group_stds else None,
        "total_completions": total_c,
        "sampled_valid_rate": round(valid_rate, 4),
        "sampled_valid_by_slice": {
            k: {"valid": v[0], "total": v[1], "rate": round(v[0] / max(1, v[1]), 4)}
            for k, v in sorted(by_slice.items())
        },
        "dead_cash_by_slice": {
            k: {"dead": v[0], "total": v[1], "rate": round(v[0] / max(1, v[1]), 4)}
            for k, v in sorted(dead_by_slice.items())
        },
        "valid_vs_valid_variance_share": round(vv_share, 4),
        "dead_cash_rate": round(dead_c / max(1, total_c), 4),
        "bh_corr98_tim90_diagnostic_rate": round(bh_diag_c / max(1, total_c), 4),
        "top1_vs_bottom1_active_bh_check": {
            "top1_winners": _agg_metas(top1_metas),
            "bottom1_losers": _agg_metas(bot1_metas),
        },
        "indicator_diversity": {
            "n_active_strategies": len(all_ind_counts),
            "distinct_sdk_indicators_total": len(unique_inds),
            "distinct_indicators_list": sorted(unique_inds),
            "mean_distinct_indicators_per_strategy": round(float(np.mean(all_ind_counts)), 2) if all_ind_counts else 0.0,
        },
        "active_reward_quantiles": (
            {
                "min": round(float(np.min(active_rews)), 4),
                "p05": round(float(np.percentile(active_rews, 5)), 4),
                "p50": round(float(np.median(active_rews)), 4),
                "p95": round(float(np.percentile(active_rews, 95)), 4),
                "max": round(float(np.max(active_rews)), 4),
            }
            if active_rews
            else None
        ),
        "reward_inversions_below_dead": inv_c,
        "median_time_in_market_pct": round(float(np.median(tims)), 1) if tims else None,
        "median_trades_per_window": round(float(np.median(trades_l)), 1) if trades_l else None,
        "canary_gate_pass": bool(
            (inf_groups / max(1, r3_groups_total + exec_groups_total)) >= 0.60
            and valid_rate >= 0.50
            and inv_c == 0
            and (dead_c / max(1, total_c)) <= 0.15
        ),
    }
    args.out_audit_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
