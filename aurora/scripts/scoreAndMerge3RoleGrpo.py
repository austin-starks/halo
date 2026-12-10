#!/usr/bin/env python3
"""
Score 4-Shard Planner (200 x K=6) + Extra Executor (40 x K=4) Rollouts on Free Nebius `Kimi-K3.1-Pro`
and Merge with Existing Scored Strategy (468) + Executor (26) Groups -> Unified 3-Role GRPO JSONL.

Zero-inversion hybrid rewards ($0.00 out-of-pocket on free Nebius Token Factory credits):
  - Role 1 (Planner V1): Hard 6-key + 100-tool catalog gate (-2.00 / -1.25) +
      Verified V2 `nebius:moonshotai/Kimi-K3.1-Pro` Plan-to-User Judge
      ([-1.00..-0.05] misaligned, [+0.75..+1.00] aligned + deep-step bonus).
  - Role 2 (Executor V6): Hard contract gate (-1.00) +
      Verified 100%-AUC `nebius:moonshotai/Kimi-K3.1-Pro` Executor-to-Plan Judge
      (-0.50 + 1.50 * score/100 in [-0.50..+1.00]).
  - Role 3 (Strategy Author + Constraints): Reuses exact already-scored 468 groups
      from `data/stage16/round2_grpo/round2_offline_grpo_stage16_v1.jsonl` ($0).

Incremental disk cache (`nebius_3role_score_cache.jsonl`) ensures resumability and zero wasted calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from gradeSemanticAlignmentNebius import (  # noqa: E402
    DEFAULT_MODEL,
    EXEC_ALIGNMENT_PROMPT,
    PLAN_ALIGNMENT_V2_PROMPT,
    _call_nebius,
    _extract_plan_text,
    _extract_user_turns_from_messages,
    _format_exec_context,
    _load_nebius_key,
)
from hfEvalProbe import _grade_executor_turn  # noqa: E402
from scorePlannerGrpoRolloutsNebius import compute_planner_reward  # noqa: E402
from scoreStage16PlannerV1 import _load_live_allowed_steps, _score_one_deterministic  # noqa: E402


def _cache_key(task_type: str, pid: str, comp: str) -> str:
    return hashlib.sha256(f"{task_type}||{pid}||{comp}".encode("utf-8")).hexdigest()[:24]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-jsonl", type=Path, default=ROOT / "data/stage16/round3_planner_grpo/planner_plus_exec_rollout_pool_240.jsonl")
    ap.add_argument("--rollouts-glob", default="data/stage16/round3_planner_rollouts/round2_v2/rollouts/r2_3role_plan_exec_b200/shard_*_of_4.jsonl")
    ap.add_argument("--base-grpo-jsonl", type=Path, default=ROOT / "data/stage16/round2_grpo/round2_offline_grpo_stage16_v1.jsonl")
    ap.add_argument("--out-grpo-jsonl", type=Path, default=ROOT / "data/stage16/round2_grpo/round2_3role_grpo_stage16_v1.jsonl")
    ap.add_argument("--out-audit-json", type=Path, default=ROOT / "data/stage16/round2_grpo/round2_3role_grpo_stage16_v1_audit.json")
    ap.add_argument("--cache-jsonl", type=Path, default=ROOT / "data/stage16/round2_grpo/nebius_3role_score_cache.jsonl")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    api_key = _load_nebius_key()
    allowed_steps = _load_live_allowed_steps()
    pmap = {r["prompt_id"]: r for r in (json.loads(l) for l in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}

    raw_files = sorted(Path("/").glob(args.rollouts_glob.lstrip("/"))) if args.rollouts_glob.startswith("/") else sorted(ROOT.glob(args.rollouts_glob))
    assert raw_files, f"No rollout files matched {args.rollouts_glob}"

    rollout_map: Dict[str, Tuple[str, List[str]]] = {}
    items: List[Tuple[str, str, int, str]] = []
    for rf in raw_files:
        for line in rf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r["prompt_id"]
            if pid not in pmap:
                continue
            comps = [c for c in (r.get("completions") or []) if c and str(c).strip()]
            if len(comps) < 2:
                continue
            tt = str(pmap[pid]["task_type"])
            rollout_map[pid] = (tt, comps)
            for idx, c in enumerate(comps):
                items.append((pid, tt, idx, c))

    # Load existing cache
    cache: Dict[str, Dict[str, Any]] = {}
    if args.cache_jsonl.exists():
        for line in args.cache_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["key"]] = rec
    cache_lock = threading.Lock()
    args.cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cache_fh = args.cache_jsonl.open("a", encoding="utf-8")

    done_counter = [0]
    total_items = len(items)
    print(f"[score3role] Scoring {total_items} completions across {len(rollout_map)} prompts (workers={args.workers}, cached={len(cache)})...", flush=True)

    def _score_one(it: Tuple[str, str, int, str]) -> Tuple[str, str, int, float, str]:
        pid, tt, idx, comp = it
        prow = pmap[pid]
        ck = _cache_key(tt, pid, comp)
        with cache_lock:
            hit = cache.get(ck)
        if hit is not None:
            return pid, tt, idx, float(hit["reward"]), str(hit["tag"])

        if tt == "planner_v1":
            det = _score_one_deterministic(comp, allowed_steps)
            if not det.get("all_hard_pass"):
                rew, tag = compute_planner_reward(det, None, is_deep_request=bool(prow.get("is_deep_request")))
            else:
                user_turns = _extract_user_turns_from_messages(prow["messages"])
                cand_plan = _extract_plan_text(comp)
                obj, _, _ = _call_nebius(
                    api_key,
                    args.model,
                    PLAN_ALIGNMENT_V2_PROMPT,
                    f"## USER TURNS\n{user_turns}\n\n## CANDIDATE PLAN\n{cand_plan}",
                    max_tokens=8192,
                )
                rew, tag = compute_planner_reward(det, obj, is_deep_request=bool(prow.get("is_deep_request")))
        else:
            g = _grade_executor_turn(prow, comp)
            if not g["contract_ok"]:
                rew, tag = -1.0, "exec_contract_fail"
            else:
                ctx = _format_exec_context(prow.get("messages") or [])
                obj, _, _ = _call_nebius(
                    api_key,
                    args.model,
                    EXEC_ALIGNMENT_PROMPT,
                    f"## CONVERSATION CONTEXT (USER REQUEST, PLAN & PRIOR TURNS)\n{ctx}\n\n## CANDIDATE NEXT ACTION\n{comp}",
                    max_tokens=8192,
                )
                if obj is not None:
                    sc = max(0.0, min(100.0, float(obj.get("score") if obj.get("score") is not None else (95.0 if obj.get("aligned") else 25.0))))
                    rew = round(-0.50 + 1.50 * (sc / 100.0), 4)
                    tag = "exec_nebius_aligned" if obj.get("aligned") else "exec_nebius_misaligned"
                else:
                    rew = 1.0 if g["kind_match"] else 0.0
                    tag = "exec_fallback"

        with cache_lock:
            rec = {"key": ck, "pid": pid, "tt": tt, "reward": rew, "tag": tag}
            cache[ck] = rec
            cache_fh.write(json.dumps(rec) + "\n")
            cache_fh.flush()
            done_counter[0] += 1
            if done_counter[0] % 100 == 0 or done_counter[0] == total_items:
                print(f"  [progress] {done_counter[0]}/{total_items} scored ({time.perf_counter()-t0:.1f}s)", flush=True)
        return pid, tt, idx, rew, tag

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            scored = list(pool.map(_score_one, items))
    finally:
        cache_fh.close()

    by_pid: Dict[str, List[Tuple[int, float, str]]] = {}
    tag_counts: Dict[str, int] = {}
    for pid, tt, idx, rew, tag in scored:
        by_pid.setdefault(pid, []).append((idx, rew, tag))
        tag_counts[tag] = tag_counts.get(tag, 0) + 1

    new_planner_rows: List[Dict[str, Any]] = []
    new_exec_rows: List[Dict[str, Any]] = []
    plan_eval_n = exec_eval_n = 0
    for pid, (tt, comps) in rollout_map.items():
        if tt == "planner_v1":
            plan_eval_n += 1
        else:
            exec_eval_n += 1
        entries = sorted(by_pid.get(pid) or [], key=lambda x: x[0])
        rews = [e[1] for e in entries]
        if len(rews) != len(comps) or (max(rews) - min(rews) <= 1e-6):
            continue
        row = {
            "prompt_id": pid,
            "task_type": tt,
            "reasoning_effort": "none",
            "prompt": pmap[pid]["messages"],
            "completions": [[{"role": "assistant", "content": c}] for c in comps],
            "rewards": rews,
        }
        if tt == "planner_v1":
            new_planner_rows.append(row)
        else:
            new_exec_rows.append(row)

    # Merge with existing scored Round-2 Strategy (468) + Executor (26) groups
    base_rows = [json.loads(l) for l in args.base_grpo_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    merged = list(base_rows) + new_planner_rows + new_exec_rows
    # Deterministic shuffle so eval split (test_size=0.05) is cleanly stratified across ALL 3 roles!
    rng = random.Random(42)
    rng.shuffle(merged)

    # Strict Halo 1.3.0 preflight validation
    seen_pids = set()
    by_role = {"role1_planner": 0, "role2_executor": 0, "role3_strategy": 0}
    tot_comps = 0
    for i, r in enumerate(merged):
        pid = r["prompt_id"]
        assert pid not in seen_pids, f"Duplicate prompt_id {pid}"
        seen_pids.add(pid)
        assert r.get("reasoning_effort") == "none"
        comps, rews = r["completions"], r["rewards"]
        assert len(comps) == len(rews) >= 2
        assert max(rews) - min(rews) > 1e-6
        for c in comps:
            assert isinstance(c, list) and len(c) == 1 and c[0].get("role") == "assistant" and isinstance(c[0].get("content"), str)
        for x in rews:
            assert isinstance(x, (int, float)) and math.isfinite(x)
        tot_comps += len(comps)
        tt = str(r.get("task_type") or "")
        if tt == "planner_v1":
            by_role["role1_planner"] += 1
        elif tt == "executor_guard":
            by_role["role2_executor"] += 1
        else:
            by_role["role3_strategy"] += 1

    args.out_grpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_grpo_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")

    audit = {
        "secs": round(time.perf_counter() - t0, 1),
        "judge_model": f"nebius:{args.model}",
        "pocket_cost_usd": 0.0,
        "new_planner_informative": f"{len(new_planner_rows)}/{plan_eval_n} ({100.0*len(new_planner_rows)/max(1,plan_eval_n):.1f}%)",
        "new_exec_informative": f"{len(new_exec_rows)}/{exec_eval_n} ({100.0*len(new_exec_rows)/max(1,exec_eval_n):.1f}%)",
        "merged_total_groups": len(merged),
        "merged_total_completions": tot_comps,
        "merged_by_role": by_role,
        "merged_role_pct": {k: round(100.0 * v / max(1, len(merged)), 1) for k, v in by_role.items()},
        "new_completion_tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: -kv[1])),
        "schema_preflight_pass": True,
        "out_grpo_jsonl": str(args.out_grpo_jsonl),
    }
    args.out_audit_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
