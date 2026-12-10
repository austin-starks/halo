#!/usr/bin/env python3
"""
Track A Round 4 — Complete Local CPU Backtest + Calibrated OpenRouter Guard Scorer & Merger.

Scores Phase-1 on-policy rollouts from `round3_3role_v1/checkpoint-200`:
  1. Role 3 (360 Universe-A daily prompts x K=16):
       Zero-exec AST compiler (`ntSdkAdapter`), `constraintVerifier`, and `simpleBacktester`
       (`relative_sortino_v3`, 5 bps next-open fills, strictly <= 2023-12-29 bars).
       Strict zero-inversion penalty hierarchy: active > -2.00 (dead) > -2.25 (const) > -2.50 (rt) > -2.75 (compile).
  2. Role 1 Planner (60 prompts x K=4) + Role 2 Executor (30 prompts x K=6):
       Deterministic hard contract/catalog gates + calibrated `PLAN_ALIGNMENT_V2_PROMPT` / `EXEC_ALIGNMENT_PROMPT`
       via OpenRouter `openai/gpt-5.6-luna` (reasoning_effort="low", resumable cache, hard cap $1.50; est ~$0.15).
       Includes explicit penalty for false-positive `Generate Portfolios` calls on non-GP Executor turns.
  3. Merges into strict Halo 1.3.0 Offline GRPO JSONL (`prompt`, `completions`, `rewards`, `reasoning_effort`)
     and uploads to `austin-starks/nexustrade-aurora-executor-v1/round4_v1/grpo/round4_3role_grpo_v1.jsonl`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
PRIV_AURORA = SCRIPTS_DIR.parent
COMP_DATA = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data")))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(PRIV_AURORA / "vendor" / "nexustrade_sdk"))

import ntSdkAdapter as nt  # noqa: E402
from constraintVerifier import verify_prompt_constraints  # noqa: E402
from gradeSemanticAlignmentNebius import (  # noqa: E402
    EXEC_ALIGNMENT_PROMPT,
    PLAN_ALIGNMENT_V2_PROMPT,
    _extract_plan_text,
    _extract_user_turns_from_messages,
    _format_exec_context,
)
from hfEvalProbe import _grade_executor_turn  # noqa: E402
from scorePlannerGrpoRolloutsNebius import compute_planner_reward  # noqa: E402
from scoreStage16PlannerV1 import _load_live_allowed_steps, _score_one_deterministic  # noqa: E402
from simpleBacktester import PriceStore, run_multi_window_backtest  # noqa: E402

MULTI_OHLC = COMP_DATA / "round2" / "multi_regime_daily_ohlcv_r2.parquet"
CRYPTO_OHLC = COMP_DATA / "round2" / "crypto_daily_ohlcv_r2.parquet"
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"

DEAD_PENALTY = -2.00
CONSTRAINT_PENALTY = -2.25
RUNTIME_PENALTY = -2.50
COMPILE_PENALTY = -2.75

JUDGE_MODEL = "openai/gpt-5.6-luna"
PIN_PER_M, POUT_PER_M = 0.20, 1.20
MAX_JUDGE_USD = 1.50


def _load_openrouter_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    for p in (
        Path(os.environ.get("AURORA_ENV_FILE", ".env")),
        Path(os.environ.get("AURORA_ALT_ENV_FILE", ".env.local")),
    ):
        if p.exists():
            for line in p.read_text(errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("OPENROUTER_API_KEY="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError("OPENROUTER_API_KEY not found")


def _parse_json_obj(txt: str) -> Optional[Dict[str, Any]]:
    s = (txt or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _call_openrouter_judge(
    api_key: str,
    system_prompt: str,
    user_text: str,
    *,
    model: str = JUDGE_MODEL,
    max_tokens: int = 1024,
) -> Tuple[Optional[Dict[str, Any]], float, Optional[str]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning": {"effort": "low"},
        "response_format": {"type": "json_object"},
    }
    body = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(1, 4):
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://nexustrade.io",
                "X-Title": "Aurora-TrackA-R4-GuardJudge",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
            usage = data.get("usage") or {}
            cost = float(usage.get("cost") or 0.0)
            if cost <= 0.0:
                cost = (int(usage.get("prompt_tokens") or 0) * PIN_PER_M + int(usage.get("completion_tokens") or 0) * POUT_PER_M) / 1e6
            obj = _parse_json_obj(content)
            return obj, cost, None if obj is not None else "json_parse_fail"
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')[:160]}"
            if e.code in (400, 401, 402, 403):
                return None, 0.0, last_err
            time.sleep(2.0 * attempt)
        except Exception as e:
            last_err = str(e)[:160]
            time.sleep(2.0 * attempt)
    return None, 0.0, last_err


def _extract_sdk_indicators(code: str) -> List[str]:
    return re.findall(
        r"\bnt\.(SMA|EMA|RSI|PriceRateOfChange|MovingAverageConvergenceDivergence|BollingerBand|"
        r"AverageTrueRange|PriceStdDev|MaxDrawdown|MaximumPrice|MinimumPrice|CrossAbove|CrossBelow|"
        r"PositionMaxDrawdown|PositionPercentChange|DynamicRebalance|dynamic_rebalance)\b",
        code,
    )


def _score_role3_one(
    prow: Dict[str, Any],
    comp: str,
    eq_store: PriceStore,
    cr_store: PriceStore,
) -> Tuple[float, Dict[str, Any]]:
    ttype = str(prow.get("task_type") or "authoring")
    spec, cerr = nt.compile_nt_sdk_isolated(comp, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
    if cerr or spec is None:
        return COMPILE_PENALTY, {"valid": False, "err": str(cerr or "compile")[:80], "task_type": ttype}
    if ttype == "constraint":
        ok, viols = verify_prompt_constraints(spec, prow.get("constraints", {}))
        if not ok:
            return CONSTRAINT_PENALTY, {"valid": False, "err": f"constraint:{viols[0][:60]}" if viols else "constraint", "task_type": ttype}
    store = cr_store if prow.get("store_kind") == "crypto_365" else eq_store
    mw = run_multi_window_backtest(
        spec,
        store,
        prow["windows"],
        ticker_map=prow["ticker_map"],
        slippage_bps=5.0,
        score_mode="relative_sortino_v3",
    )
    if not mw["valid"]:
        return RUNTIME_PENALTY, {"valid": False, "err": str(mw.get("error") or "runtime")[:80], "task_type": ttype}
    wins = mw.get("windows") or []
    is_dead = all(abs(float(w.get("score", 0.0)) - DEAD_PENALTY) < 1e-4 for w in wins) if wins else (abs(float(mw["aggregate_score"]) - DEAD_PENALTY) < 1e-4)
    tim = float(np.mean([(1.0 - float(w.get("avg_cash_fraction", 1.0))) * 100.0 for w in wins])) if wins else 0.0
    trades = float(np.mean([float(w.get("num_trades", 0)) for w in wins])) if wins else 0.0
    alpha = float(mw["mean_alpha_pct"])
    bh_corr = float(mw.get("mean_bh_daily_corr", 0.0))
    bh_diag = bool(tim >= 90.0 and bh_corr >= 0.98)
    inds = sorted(set(_extract_sdk_indicators(comp)))
    if is_dead:
        return DEAD_PENALTY, {"valid": True, "is_dead": True, "bh_corr98": bh_diag, "tim": tim, "trades": trades, "alpha": alpha, "bh_corr": bh_corr, "indicators": inds}
    rew = float(mw["aggregate_score"])
    if not math.isfinite(rew):
        return RUNTIME_PENALTY, {"valid": False, "err": "non_finite"}
    # Safety guard: ensure zero inversion below DEAD_PENALTY
    if rew <= DEAD_PENALTY + 1e-3:
        rew = DEAD_PENALTY + 0.01
    return round(rew, 6), {
        "valid": True,
        "is_dead": False,
        "bh_corr98": bh_diag,
        "tim": round(tim, 1),
        "trades": round(trades, 1),
        "alpha": round(alpha, 2),
        "sortino": round(float(mw["mean_sortino"]), 3),
        "max_dd": round(float(mw["mean_max_drawdown"]), 2),
        "bh_corr": round(bh_corr, 3),
        "indicators": inds,
    }


def _pred_calls_gp(comp: str) -> bool:
    low = (comp or "").lower()
    return ("generate_portfolios" in low) or ('"generate portfolios"' in low) or ("generate portfolios" in low and '"actions"' in low)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r4-dir", type=Path, default=COMP_DATA / "round4")
    ap.add_argument("--rollout-dir", type=Path, default=COMP_DATA / "round4/rollouts/r4_ckpt200_sglang")
    ap.add_argument("--role3-prompts", type=Path, default=None)
    ap.add_argument("--guard-prompts", type=Path, default=None)
    ap.add_argument("--out-name", default="round4_3role_grpo_v1")
    ap.add_argument("--hf-subdir", default="round4_v1/grpo")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge-workers", type=int, default=12)
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    r3_p = args.role3_prompts or (args.r4_dir / "round4_role3_prompts_360.jsonl")
    g_p = args.guard_prompts or (args.r4_dir / "round4_guard_prompts_90.jsonl")
    r3_prompts = {r["prompt_id"]: r for r in map(json.loads, r3_p.open())}
    g_prompts = {r["prompt_id"]: r for r in map(json.loads, g_p.open())}

    r3_rollouts_p = args.rollout_dir / "role3_k16.jsonl"
    g_rollouts_p = args.rollout_dir / "guard_pe.jsonl"
    assert r3_rollouts_p.is_file() and g_rollouts_p.is_file(), f"Missing rollouts in {args.rollout_dir}"

    # Dedupe by prompt_id (keep latest if resumed)
    r3_raw: Dict[str, Dict[str, Any]] = {}
    for ln in r3_rollouts_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            r3_raw[str(obj["prompt_id"])] = obj
    g_raw: Dict[str, Dict[str, Any]] = {}
    for ln in g_rollouts_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            g_raw[str(obj["prompt_id"])] = obj

    print(f"[1/3] Scoring Role-3 ({len(r3_raw)} prompts) on local CPU ({args.workers} workers)...", flush=True)
    eq_store = PriceStore(pd.read_parquet(MULTI_OHLC))
    cr_store = PriceStore(pd.read_parquet(CRYPTO_OHLC))

    grpo_rows: List[Dict[str, Any]] = []
    r3_total_c, r3_valid_c, r3_dead_c, r3_bh98_c, r3_inv_c = 0, 0, 0, 0, 0
    r3_inf_groups = 0
    active_rews, top1_alphas, bot1_alphas, top1_corrs, top1_tims, group_stds = [], [], [], [], [], []
    by_slice: Dict[str, List[int]] = {}
    vv_num, vv_den = 0.0, 0.0
    unique_inds: set[str] = set()
    ind_counts: List[int] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, (pid, raw) in enumerate(sorted(r3_raw.items()), 1):
            prow = r3_prompts.get(pid)
            if not prow:
                continue
            comps = [c for c in (raw.get("completions") or []) if c and str(c).strip()]
            if len(comps) < 2:
                continue
            scored = list(pool.map(lambda c: _score_role3_one(prow, c, eq_store, cr_store), comps))
            rews = [s[0] for s in scored]
            metas = [s[1] for s in scored]

            skey = f"{prow['task_type']}_{prow['store_kind']}"
            by_slice.setdefault(skey, [0, 0])
            for rv, mt in zip(rews, metas):
                r3_total_c += 1
                by_slice[skey][1] += 1
                if mt.get("valid") and not mt.get("is_dead"):
                    r3_valid_c += 1
                    by_slice[skey][0] += 1
                    active_rews.append(rv)
                    if rv < DEAD_PENALTY:
                        r3_inv_c += 1
                    if mt.get("bh_corr98"):
                        r3_bh98_c += 1
                    inds = mt.get("indicators") or []
                    unique_inds.update(inds)
                    ind_counts.append(len(inds))
                elif mt.get("is_dead"):
                    r3_dead_c += 1

            for i in range(len(rews)):
                vi = bool(metas[i].get("valid")) and not bool(metas[i].get("is_dead"))
                for j in range(i + 1, len(rews)):
                    vj = bool(metas[j].get("valid")) and not bool(metas[j].get("is_dead"))
                    sq = (rews[i] - rews[j]) ** 2
                    vv_den += sq
                    if vi and vj:
                        vv_num += sq

            act_pairs = [(rv, mt) for rv, mt in zip(rews, metas) if mt.get("valid") and not mt.get("is_dead")]
            if len(act_pairs) >= 2:
                act_pairs.sort(key=lambda x: x[0])
                bot1_alphas.append(float(act_pairs[0][1]["alpha"]))
                top1_alphas.append(float(act_pairs[-1][1]["alpha"]))
                top1_corrs.append(float(act_pairs[-1][1]["bh_corr"]))
                top1_tims.append(float(act_pairs[-1][1]["tim"]))

            std = float(np.std(rews))
            if max(rews) - min(rews) > 1e-6:
                r3_inf_groups += 1
                group_stds.append(std)
                grpo_rows.append(
                    {
                        "prompt": [{"role": "user", "content": str(prow["prompt"])}],
                        "completions": [[{"role": "assistant", "content": c}] for c in comps],
                        "rewards": [float(x) for x in rews],
                        "reasoning_effort": "none",
                    }
                )
            if idx % 60 == 0 or idx == len(r3_raw):
                print(
                    f"  [role3] {idx}/{len(r3_raw)} | valid={r3_valid_c}/{max(1,r3_total_c)} ({100*r3_valid_c/max(1,r3_total_c):.1f}%) "
                    f"| inf_groups={r3_inf_groups} | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    print(f"[2/3] Scoring Role-1 Planner + Role-2 Executor guards ({len(g_raw)} prompts)...", flush=True)
    or_key = _load_openrouter_key()
    allowed_steps = _load_live_allowed_steps(COMP_DATA / "stage16" / "aurora_planner_v1_assets.json")
    cache_path = args.r4_dir / "openrouter_r4_guard_cache.jsonl"
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                cache[rec["key"]] = rec
    cache_lock = threading.Lock()
    judge_spend = [0.0]
    stop_judge = [False]
    tag_counts: Counter[str] = Counter()

    def _clean_msgs(row: Dict[str, Any]) -> List[Dict[str, str]]:
        msgs = [dict(m) for m in (row.get("messages") or [])]
        while msgs and msgs[-1].get("role") == "assistant":
            msgs.pop()
        return msgs

    def _score_guard_item(pid: str, tt: str, comp: str) -> Tuple[float, str]:
        prow = g_prompts[pid]
        ck = hashlib.sha256(f"{tt}||{pid}||{comp}".encode("utf-8")).hexdigest()[:24]
        with cache_lock:
            hit = cache.get(ck)
        if hit is not None:
            return float(hit["reward"]), str(hit["tag"])

        if tt == "planner_v1":
            det = _score_one_deterministic(comp, allowed_steps)
            if not det.get("all_hard_pass"):
                rew, tag = compute_planner_reward(det, None, is_deep_request=bool(prow.get("is_deep_request")))
            else:
                with cache_lock:
                    capped = stop_judge[0]
                if capped:
                    rew, tag = 0.5, "plan_cap_fallback"
                else:
                    user_turns = _extract_user_turns_from_messages(prow["messages"])
                    cand_plan = _extract_plan_text(comp)
                    obj, c_usd, _ = _call_openrouter_judge(
                        or_key,
                        PLAN_ALIGNMENT_V2_PROMPT,
                        f"## USER TURNS\n{user_turns}\n\n## CANDIDATE PLAN\n{cand_plan}",
                    )
                    with cache_lock:
                        judge_spend[0] += c_usd
                        if judge_spend[0] >= MAX_JUDGE_USD:
                            stop_judge[0] = True
                    rew, tag = compute_planner_reward(det, obj, is_deep_request=bool(prow.get("is_deep_request")))
        else:
            g = _grade_executor_turn(prow, comp)
            gold_has_gp = "generate" in json.dumps(prow.get("goldTools") or []).lower()
            fp_gp = (not gold_has_gp) and _pred_calls_gp(comp)
            if not g["contract_ok"]:
                rew, tag = -1.0, "exec_contract_fail"
            elif fp_gp:
                rew, tag = -0.60, "exec_false_positive_gp"
            else:
                with cache_lock:
                    capped = stop_judge[0]
                if capped:
                    rew, tag = (1.0 if g["kind_match"] else 0.0), "exec_cap_fallback"
                else:
                    ctx = _format_exec_context(_clean_msgs(prow))
                    obj, c_usd, _ = _call_openrouter_judge(
                        or_key,
                        EXEC_ALIGNMENT_PROMPT,
                        f"## CONVERSATION CONTEXT (USER REQUEST, PLAN & PRIOR TURNS)\n{ctx}\n\n## CANDIDATE NEXT ACTION\n{comp}",
                    )
                    with cache_lock:
                        judge_spend[0] += c_usd
                        if judge_spend[0] >= MAX_JUDGE_USD:
                            stop_judge[0] = True
                    if obj is not None:
                        sc = max(0.0, min(100.0, float(obj.get("score") if obj.get("score") is not None else (95.0 if obj.get("aligned") else 25.0))))
                        rew = round(-0.50 + 1.50 * (sc / 100.0), 4)
                        tag = "exec_aligned" if obj.get("aligned") else "exec_misaligned"
                    else:
                        rew, tag = (1.0 if g["kind_match"] else 0.0), "exec_fallback"

        with cache_lock:
            rec = {"key": ck, "pid": pid, "tt": tt, "reward": float(rew), "tag": tag}
            cache[ck] = rec
            with cache_path.open("a", encoding="utf-8") as cfh:
                cfh.write(json.dumps(rec) + "\n")
        return float(rew), tag

    plan_inf, exec_inf = 0, 0
    plan_tot, exec_tot = 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_workers) as jpool:
        for pid, raw in sorted(g_raw.items()):
            prow = g_prompts.get(pid)
            if not prow:
                continue
            tt = str(prow["task_type"])
            comps = [c for c in (raw.get("completions") or []) if c and str(c).strip()]
            if len(comps) < 2:
                continue
            if tt == "planner_v1":
                plan_tot += 1
            else:
                exec_tot += 1
            scored = list(jpool.map(lambda c: _score_guard_item(pid, tt, c), comps))
            rews = [s[0] for s in scored]
            for _, tg in scored:
                tag_counts[tg] += 1
            if max(rews) - min(rews) > 1e-6:
                if tt == "planner_v1":
                    plan_inf += 1
                else:
                    exec_inf += 1
                grpo_rows.append(
                    {
                        "prompt": _clean_msgs(prow),
                        "completions": [[{"role": "assistant", "content": c}] for c in comps],
                        "rewards": [float(x) for x in rews],
                        "reasoning_effort": "none",
                    }
                )

    print(f"[3/3] Shuffling, validating schema, and writing Round-4 GRPO dataset...", flush=True)
    rng = random.Random(42)
    rng.shuffle(grpo_rows)

    # Hard Halo 1.3.0 schema preflight
    total_completions = 0
    for row in grpo_rows:
        assert isinstance(row["prompt"], list) and len(row["prompt"]) >= 1
        assert isinstance(row["completions"], list) and len(row["completions"]) == len(row["rewards"]) >= 2
        assert all(isinstance(c, list) and len(c) == 1 and c[0].get("role") == "assistant" for c in row["completions"])
        assert all(math.isfinite(r) for r in row["rewards"])
        assert max(row["rewards"]) - min(row["rewards"]) > 1e-6
        assert row["reasoning_effort"] == "none"
        total_completions += len(row["completions"])

    out_grpo = args.r4_dir / f"{args.out_name}.jsonl"
    with out_grpo.open("w", encoding="utf-8") as fh:
        for row in grpo_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    audit = {
        "score_mode": "relative_sortino_v3",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "judge_model": JUDGE_MODEL,
        "judge_spend_usd": round(judge_spend[0], 4),
        "merged_total_groups": len(grpo_rows),
        "merged_total_completions": total_completions,
        "role3": {
            "informative_groups": f"{r3_inf_groups}/{len(r3_raw)}",
            "total_completions": r3_total_c,
            "sampled_valid_rate": round(r3_valid_c / max(1, r3_total_c), 4),
            "dead_cash_rate": round(r3_dead_c / max(1, r3_total_c), 4),
            "bh_corr98_rate": round(r3_bh98_c / max(1, r3_total_c), 4),
            "reward_inversions": r3_inv_c,
            "valid_vs_valid_variance_share": round(vv_num / max(1e-12, vv_den), 4),
            "within_group_std_median": round(float(np.median(group_stds)), 4) if group_stds else 0.0,
            "by_slice": {k: {"valid": v[0], "total": v[1], "rate": round(v[0] / max(1, v[1]), 4)} for k, v in sorted(by_slice.items())},
            "top1_mean_alpha_pct": round(float(np.mean(top1_alphas)), 2) if top1_alphas else None,
            "bot1_mean_alpha_pct": round(float(np.mean(bot1_alphas)), 2) if bot1_alphas else None,
            "top1_mean_bh_corr": round(float(np.mean(top1_corrs)), 3) if top1_corrs else None,
            "top1_mean_tim_pct": round(float(np.mean(top1_tims)), 1) if top1_tims else None,
            "distinct_indicators": len(unique_inds),
            "mean_indicators_per_strat": round(float(np.mean(ind_counts)), 2) if ind_counts else 0.0,
            "active_reward_quantiles": {
                "min": round(float(np.min(active_rews)), 4),
                "p05": round(float(np.percentile(active_rews, 5)), 4),
                "p50": round(float(np.median(active_rews)), 4),
                "p95": round(float(np.percentile(active_rews, 95)), 4),
                "max": round(float(np.max(active_rews)), 4),
            } if active_rews else {},
        },
        "guards": {
            "planner_informative": f"{plan_inf}/{plan_tot}",
            "exec_informative": f"{exec_inf}/{exec_tot}",
            "tag_counts": dict(tag_counts.most_common(15)),
        },
        "schema_preflight_pass": True,
        "out_grpo_jsonl": str(out_grpo),
    }
    out_audit = args.r4_dir / f"{args.out_name}_audit.json"
    out_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    if args.upload:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(out_grpo),
            path_in_repo=f"{args.hf_subdir}/{args.out_name}.jsonl",
            repo_id=DATASET_REPO,
            repo_type="dataset",
        )
        api.upload_file(
            path_or_fileobj=str(out_audit),
            path_in_repo=f"{args.hf_subdir}/{args.out_name}_audit.json",
            repo_id=DATASET_REPO,
            repo_type="dataset",
        )
        print(f"✓ Uploaded GRPO dataset & audit -> {DATASET_REPO}/{args.hf_subdir}/", flush=True)

    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
