#!/usr/bin/env python3
"""
Deterministic Stage-2 Rollout Scorer -> Halo 1.3.0 OfflineGRPOTrainer JSONL.

Scores all 4 candidate completions per prompt across:
  1. `sdk_authoring` (350 prompts, Universe A, T1-T3 Daily & M_T1-M_T3 Minute):
     Zero-exec AST interpreter + simpleBacktester.py (isolated=True, next_open, 5 bps).
  2. `corpus_alpha_rank` (75 prompts, pre-2024 NexusTrade Rust runs):
     JSON selection mapped linearly to the real pre-2024 Rust risk-adjusted composite.
  3. `executor_guard` (75 prompts, zero-eval-overlap Pillar-1/2/3 guards):
     Exact schemaValid + oneOf allowlist + zero hallucinated ObjectIds + kind/tool match.

Emits Halo OfflineGRPOTrainer JSONL (`prompt`, `completions`, `rewards`) +
full reward-variance & non-degenerate-group audit JSON.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent / "vendor" / "nexustrade_sdk"))

from constraintVerifier import verify_prompt_constraints
from hfEvalProbe import _grade_executor_turn
from ntSdkAdapter import compile_nt_sdk_isolated
from simpleBacktester import PriceStore, run_multi_window_backtest, run_sdk_multi_window_backtest

ROOT = SCRIPTS_DIR.parent
DAILY_PARQUET = ROOT / "data" / "ohlc" / "iex_daily_ohlcv_48_unbiased.parquet"
MINUTE_PARQUET = ROOT / "data" / "ohlc" / "iex_1min_ohlcv_12_windows.parquet"


def score_sdk_completion(
    row: Dict[str, Any],
    completion: str,
    dstore: PriceStore,
    mstore: PriceStore,
    *,
    isolated: bool = True,
) -> Tuple[float, Dict[str, Any]]:
    store = dstore if row["interval"] == "Day" else mstore
    constraints = row.get("constraints")
    if constraints:
        spec, comp_err = compile_nt_sdk_isolated(completion)
        if spec is None or comp_err is not None:
            return -1.0, {"compiled": False, "valid": False, "constraints_ok": False, "error": comp_err}
        c_ok, violations = verify_prompt_constraints(spec, constraints)
        if not c_ok:
            # Strict penalty for ignoring explicit user constraints — worse than any compliant active strategy!
            return -0.75, {
                "compiled": True,
                "valid": False,
                "constraints_ok": False,
                "constraint_violations": violations,
                "error": f"constraint_violation:{violations[0]}",
            }
        mw = run_multi_window_backtest(
            spec,
            store,
            row["windows"],
            ticker_map=row["ticker_map"],
            execution="next_open",
            slippage_bps=5.0,
        )
        mw["compiled"] = True
    else:
        mw = run_sdk_multi_window_backtest(
            completion,
            store,
            row["windows"],
            ticker_map=row["ticker_map"],
            execution="next_open",
            slippage_bps=5.0,
            isolated=isolated,
        )
    if not mw["valid"]:
        # Small distinction between compiled-but-runtime-invalid (-0.85) vs syntax/AST failure (-1.0)
        reward = -0.85 if mw.get("compiled") else -1.0
        return reward, {"compiled": bool(mw.get("compiled")), "valid": False, "constraints_ok": True, "error": mw.get("error")}

    score = float(mw["aggregate_score"])
    # Mild churn penalty (> 120 trades per window on average) to discourage slippage-blind overtrading
    wins = mw.get("windows") or []
    avg_trades = float(np.mean([w.get("num_trades", 0) for w in wins])) if wins else 0.0
    if avg_trades > 120.0:
        score -= min(0.15, (avg_trades - 120.0) / 1000.0)
    # Check whether strategy is actually active (dead/idle-cash returns exactly -0.50 on all windows)
    is_dead = all(abs(float(w.get("score", 0.0)) + 0.50) < 1e-4 for w in wins) if wins else (abs(score + 0.50) < 1e-4)
    if is_dead:
        score = -0.50
    else:
        # Strict tier floor so EVERY compliant active strategy strictly outranks:
        #   syntax(-1.00) < runtime(-0.85) < constraint_violation(-0.75) < dead_cash(-0.50) < active[-0.45..+1.00]
        score = max(-0.45, score)
    return round(score, 6), {
        "compiled": True,
        "valid": True,
        "constraints_ok": True,
        "is_dead_cash": is_dead,
        "sortino": mw.get("mean_sortino"),
        "alpha_pct": mw.get("mean_alpha_pct"),
        "max_dd": mw.get("mean_max_drawdown"),
        "avg_trades": round(avg_trades, 1),
    }


def score_corpus_rank_completion(row: Dict[str, Any], completion: str) -> Tuple[float, Dict[str, Any]]:
    raw = completion.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    cand = fence.group(1).strip() if fence else raw
    try:
        obj = json.loads(cand)
        if not isinstance(obj, dict):
            raise ValueError("not dict")
    except Exception:
        return -1.0, {"valid": False, "reason": "invalid_json"}

    sel = str(obj.get("selected", "")).strip().upper()
    reasoning = str(obj.get("reasoning", "")).strip()
    cscores: Dict[str, float] = row["candidate_scores"]
    if sel not in cscores:
        return -0.8, {"valid": False, "reason": f"invalid_choice:{sel}"}

    vals = list(cscores.values())
    lo, hi = min(vals), max(vals)
    norm = (cscores[sel] - lo) / (hi - lo) if hi > lo + 1e-9 else 0.5
    # Map [0, 1] -> [-0.3, +1.0], with small penalty if reasoning is missing
    reward = -0.3 + 1.3 * norm
    if len(reasoning) < 20:
        reward -= 0.15
    return round(float(reward), 6), {
        "valid": True,
        "selected": sel,
        "is_best": sel == row["best_label"],
    }


def score_executor_completion(row: Dict[str, Any], completion: str) -> Tuple[float, Dict[str, Any]]:
    # _grade_executor_turn expects `row["messages"]` ending with assistant turn (it reads [:-1] for prefix_ids)
    grade_row = {
        "messages": list(row["messages"]) + [{"role": "assistant", "content": row.get("gold_assistant", "")}],
        "idsInPrefix": row.get("idsInPrefix") or [],
        "goldKind": row.get("goldKind"),
        "goldTools": row.get("goldTools") or [],
    }
    g = _grade_executor_turn(grade_row, completion)
    # Contract-first soft-overlap reward:
    # - Hard -1.0 if schema, allowlist, or ObjectId safety gate fails
    # - +0.10 if contract passes but wrong mode (tool call vs finalAnswer)
    # - +0.70 if contract passes + right mode with a valid alternative tool
    # - +0.70..+1.00 scaled by soft Jaccard tool overlap (never penalizes valid alternative tool orders as failures)
    if not g["contract_ok"]:
        reward = -1.0
    else:
        reward = -1.0 + 2.0 * float(g["score"])
    return round(float(reward), 6), g


def _run_self_test() -> int:
    print("Running scoreStage2Rollouts self-test...")
    dstore = PriceStore.from_parquet(str(DAILY_PARQUET), interval="Day")
    mstore = PriceStore.from_parquet(str(MINUTE_PARQUET), interval="Minute")
    rows = [json.loads(l) for l in (ROOT / "data" / "stage2" / "stage2_authoring_500.jsonl").read_text().splitlines()]
    sdk_row = next(r for r in rows if r["task_type"] == "sdk_authoring" and r["interval"] == "Day")
    corpus_row = next(r for r in rows if r["task_type"] == "corpus_alpha_rank")
    exec_row = next(r for r in rows if r["task_type"] == "executor_guard")

    good_sdk = (
        "```python\nimport nexustrade as nt\n"
        "book = nt.portfolio('Trend', [\n"
        "    nt.strategy('Buy', (nt.Price('ASSET_1') > nt.SMA('ASSET_1', 50)) & (nt.PositionValue('ASSET_1') <= nt.Value(0)), nt.buy(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of buying power')),\n"
        "    nt.strategy('Sell', (nt.Price('ASSET_1') < nt.SMA('ASSET_1', 50)) & (nt.PositionValue('ASSET_1') > nt.Value(0)), nt.sell(nt.stock_asset('ASSET_1'), 100, allocation_type='percent of position')),\n"
        "], initial_value=10000)\n```"
    )
    r_good, m_good = score_sdk_completion(sdk_row, good_sdk, dstore, mstore, isolated=True)
    r_bad, _ = score_sdk_completion(sdk_row, "not valid python {{{", dstore, mstore, isolated=True)
    assert m_good["valid"] and r_good > -0.5 and r_bad == -1.0, (r_good, m_good, r_bad)

    best_lbl = corpus_row["best_label"]
    r_c_good, m_c_good = score_corpus_rank_completion(
        corpus_row, json.dumps({"selected": best_lbl, "reasoning": "Clean intermediate trend filter with lower whipsaw and stronger drawdown protection."})
    )
    r_c_bad, _ = score_corpus_rank_completion(corpus_row, "invalid json")
    assert m_c_good["is_best"] and abs(r_c_good - 1.0) < 1e-6 and r_c_bad == -1.0, (r_c_good, r_c_bad)

    r_e_good, m_e_good = score_executor_completion(exec_row, exec_row["gold_assistant"])
    r_e_bad, _ = score_executor_completion(exec_row, "not json")
    assert r_e_good > 0.5 and r_e_bad == -1.0, (r_e_good, m_e_good, r_e_bad)

    print(f"SELF-TEST PASSED: sdk=({r_good:+.4f} vs {r_bad:+.4f}), corpus=({r_c_good:+.4f} vs {r_c_bad:+.4f}), exec=({r_e_good:+.4f} vs {r_e_bad:+.4f})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--prompts-jsonl", type=Path, default=ROOT / "data" / "stage2" / "stage2_authoring_500.jsonl")
    parser.add_argument("--rollout-glob", type=str, default="")
    parser.add_argument("--out-grpo-jsonl", type=Path, default=ROOT / "data" / "stage2" / "stage2_offline_grpo.jsonl")
    parser.add_argument("--out-audit-json", type=Path, default=ROOT / "data" / "stage2" / "stage2_offline_grpo_audit.json")
    parser.add_argument("--no-isolated", action="store_true", help="Disable subprocess isolation (trusted speed mode)")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test()

    t0 = time.perf_counter()
    prompt_rows = [json.loads(l) for l in args.prompts_jsonl.read_text().splitlines() if l.strip()]
    prompt_map = {r["prompt_id"]: r for r in prompt_rows}

    shard_paths = sorted(glob.glob(args.rollout_glob))
    if not shard_paths:
        raise SystemExit(f"No rollout files matched: {args.rollout_glob}")
    rollout_map: Dict[str, List[str]] = {}
    for sp in shard_paths:
        for line in Path(sp).read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rollout_map[obj["prompt_id"]] = obj["completions"]
    print(f"Loaded {len(rollout_map)}/{len(prompt_rows)} prompt rollout groups from {len(shard_paths)} shards")

    dstore = PriceStore.from_parquet(str(DAILY_PARQUET), interval="Day")
    mstore = PriceStore.from_parquet(str(MINUTE_PARQUET), interval="Minute")

    grpo_rows: List[Dict[str, Any]] = []
    stats: Dict[str, Dict[str, Any]] = {
        k: {"groups": 0, "non_degenerate": 0, "rewards": [], "best_rewards": [], "valid_count": 0, "total_comps": 0}
        for k in ("sdk_authoring", "corpus_alpha_rank", "executor_guard")
    }

    from concurrent.futures import ThreadPoolExecutor

    def _score_one(ttype: str, row: Dict[str, Any], comp: str) -> Tuple[float, Dict[str, Any]]:
        if ttype == "sdk_authoring":
            return score_sdk_completion(row, comp, dstore, mstore, isolated=not args.no_isolated)
        if ttype == "corpus_alpha_rank":
            return score_corpus_rank_completion(row, comp)
        return score_executor_completion(row, comp)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for pid, row in prompt_map.items():
            comps = rollout_map.get(pid)
            if not comps or len(comps) < 2:
                continue
            ttype = row["task_type"]
            scored_pairs = list(pool.map(lambda c: _score_one(ttype, row, c), comps))
            rewards: List[float] = []
            valid_c = 0
            for rew, meta in scored_pairs:
                if ttype == "executor_guard":
                    if meta.get("contract_ok", meta.get("schema_valid")):
                        valid_c += 1
                elif meta.get("valid"):
                    valid_c += 1
                if not math.isfinite(rew):
                    rew = -1.0
                rewards.append(float(rew))

            st = stats[ttype]
            st["groups"] += 1
            st["total_comps"] += len(comps)
            st["valid_count"] += valid_c
            st["rewards"].extend(rewards)
            st["best_rewards"].append(max(rewards))
            if float(np.std(rewards)) > 1e-4:
                st["non_degenerate"] += 1

            prompt_msgs = list(row["messages"]) if ttype == "executor_guard" else [{"role": "user", "content": row["prompt"]}]
            grpo_rows.append({
                "prompt": prompt_msgs,
                "completions": [[{"role": "assistant", "content": c}] for c in comps],
                "rewards": rewards,
                "reasoning_effort": "none",
            })

    args.out_grpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_grpo_jsonl.open("w") as f:
        for r in grpo_rows:
            f.write(json.dumps(r) + "\n")

    audit: Dict[str, Any] = {
        "total_groups": len(grpo_rows),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "by_task": {},
    }
    for k, st in stats.items():
        if st["groups"] == 0:
            continue
        audit["by_task"][k] = {
            "groups": st["groups"],
            "non_degenerate_groups": st["non_degenerate"],
            "non_degenerate_rate": round(st["non_degenerate"] / st["groups"], 4),
            "valid_rate": round(st["valid_count"] / max(1, st["total_comps"]), 4),
            "mean_reward": round(float(np.mean(st["rewards"])), 4),
            "mean_best_of_k_reward": round(float(np.mean(st["best_rewards"])), 4),
            "std_reward": round(float(np.std(st["rewards"])), 4),
        }
    args.out_audit_json.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
