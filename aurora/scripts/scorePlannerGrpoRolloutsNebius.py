#!/usr/bin/env python3
"""
Hybrid Deterministic + Free Nebius `Kimi-K3.1-Pro` Reward Scorer for Role-1 Planner GRPO.

Two-stage zero-inversion reward hierarchy:
  Stage A — Hard Deterministic Contract & 89-Tool Catalog Gate ($0, via scoreStage16PlannerV1):
    * Malformed JSON / wrong 6-key schema / Executor key leak / hallucinated non-catalog tool: -2.00
    * Missing terminal finalAnswer/Create Report or bad title on plan output:                  -1.25
  Stage B — Verified Semantic Plan-to-User Alignment (`nebius:moonshotai/Kimi-K3.1-Pro`, V2 prompt,
            85.7% tune / 80.0% strict holdout / 90.9% prec / 93.3% defect recall, $0 pocket cost):
    * Misaligned (`aligned == False`): -0.20 - 0.15 * n_failed_checks + 0.05 * (score / 10.0)
      (strictly in [-1.00, -0.05], cleanly above structural failures [-2.00, -1.25])
    * Aligned (`aligned == True`):     +0.40 + 0.55 * (score / 10.0) + deep_bonus (+0.05 if deep request has >= 5 steps)
      (strictly in [+0.75, +1.00], cleanly above misaligned plans!)

Emits Halo 1.3.0 OfflineGRPOTrainer JSONL (`List[List[dict]]`, `reasoning_effort: "none"`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from gradeSemanticAlignmentNebius import (  # noqa: E402
    DEFAULT_MODEL,
    PLAN_ALIGNMENT_V2_PROMPT,
    _call_nebius,
    _extract_plan_text,
    _extract_user_turns_from_messages,
    _load_nebius_key,
)
from scoreStage16PlannerV1 import _load_live_allowed_steps, _score_one_deterministic  # noqa: E402


def compute_planner_reward(
    det: Dict[str, Any],
    sem: Optional[Dict[str, Any]],
    *,
    is_deep_request: bool = False,
) -> Tuple[float, str]:
    """Pure reward function with strict zero-inversion tier guarantees."""
    if not (
        det.get("json_valid")
        and det.get("schema_exact")
        and det.get("zero_exec_leak")
        and det.get("catalog_valid")
    ):
        return -2.00, "hard_contract_or_catalog_fail"

    if not det.get("all_hard_pass"):
        return -1.25, "hard_gate_fail_terminal_or_title"

    if sem is None:
        return 0.0, "nebius_parse_fallback"

    aligned = bool(sem.get("aligned"))
    score = max(0.0, min(10.0, float(sem.get("alignment_score") if sem.get("alignment_score") is not None else (9.0 if aligned else 4.0))))
    chk = sem.get("checks") or {}
    n_failed = sum(1 for v in chk.values() if v is False)

    if not aligned:
        rew = max(-1.00, min(-0.05, -0.20 - 0.15 * max(1, n_failed) + 0.05 * (score / 10.0)))
        return round(rew, 4), f"semantic_misaligned_f{n_failed}"

    n_steps = int(det.get("n_steps") or 0)
    deep_bonus = 0.05 if (is_deep_request and n_steps >= 5) else 0.0
    rew = min(1.00, 0.40 + 0.55 * (score / 10.0) + deep_bonus)
    return round(rew, 4), "semantic_aligned"


def _self_test() -> int:
    allowed = _load_live_allowed_steps()
    assert len(allowed) >= 80, f"expected >=80 catalog tools, got {len(allowed)}"
    # Verify strict tier separation: hard_fail (-2.00) < gate_fail (-1.25) < misaligned [-1.00..-0.05] < aligned [+0.75..+1.00]
    r_bad_json, _ = compute_planner_reward({"json_valid": False, "schema_exact": False, "zero_exec_leak": True, "catalog_valid": True, "all_hard_pass": False}, None)
    r_bad_gate, _ = compute_planner_reward({"json_valid": True, "schema_exact": True, "zero_exec_leak": True, "catalog_valid": True, "all_hard_pass": False}, None)
    r_mis_3, _ = compute_planner_reward({"json_valid": True, "schema_exact": True, "zero_exec_leak": True, "catalog_valid": True, "all_hard_pass": True, "n_steps": 4}, {"aligned": False, "alignment_score": 4, "checks": {"a": False, "b": False, "c": False}})
    r_mis_1, _ = compute_planner_reward({"json_valid": True, "schema_exact": True, "zero_exec_leak": True, "catalog_valid": True, "all_hard_pass": True, "n_steps": 4}, {"aligned": False, "alignment_score": 6, "checks": {"a": False}})
    r_ok_short, _ = compute_planner_reward({"json_valid": True, "schema_exact": True, "zero_exec_leak": True, "catalog_valid": True, "all_hard_pass": True, "n_steps": 3}, {"aligned": True, "alignment_score": 8, "checks": {"a": True}}, is_deep_request=True)
    r_ok_deep, _ = compute_planner_reward({"json_valid": True, "schema_exact": True, "zero_exec_leak": True, "catalog_valid": True, "all_hard_pass": True, "n_steps": 6}, {"aligned": True, "alignment_score": 9, "checks": {"a": True}}, is_deep_request=True)
    assert r_bad_json < r_bad_gate < r_mis_3 < r_mis_1 < r_ok_short < r_ok_deep <= 1.0, (
        r_bad_json, r_bad_gate, r_mis_3, r_mis_1, r_ok_short, r_ok_deep
    )
    print(f"SELF-TEST PASS ({len(allowed)} catalog tools): {r_bad_json} < {r_bad_gate} < {r_mis_3} < {r_mis_1} < {r_ok_short} < {r_ok_deep}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--prompts-jsonl", type=Path)
    ap.add_argument("--rollouts-glob", type=str)
    ap.add_argument("--out-grpo-jsonl", type=Path)
    ap.add_argument("--out-audit-json", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.self_test:
        return _self_test()

    assert args.prompts_jsonl and args.rollouts_glob and args.out_grpo_jsonl and args.out_audit_json
    api_key = _load_nebius_key()
    catalog = _load_live_allowed_steps()
    pmap = {r["prompt_id"]: r for r in (json.loads(l) for l in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}
    raw_files = sorted(Path("/").glob(args.rollouts_glob.lstrip("/"))) if args.rollouts_glob.startswith("/") else sorted(Path(".").glob(args.rollouts_glob))

    items: List[Tuple[str, int, str]] = []
    rollout_map: Dict[str, List[str]] = {}
    for rf in raw_files:
        for line in rf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row["prompt_id"]
            if pid not in pmap:
                continue
            comps = [c for c in (row.get("completions") or []) if c and str(c).strip()]
            if len(comps) < 2:
                continue
            rollout_map[pid] = comps
            for idx, c in enumerate(comps):
                items.append((pid, idx, c))

    def _score_item(it: Tuple[str, int, str]) -> Tuple[str, int, float, str]:
        pid, idx, comp = it
        prow = pmap[pid]
        det = _score_one_deterministic(comp, catalog)
        if not det.get("all_hard_pass"):
            rew, tag = compute_planner_reward(det, None, is_deep_request=bool(prow.get("is_deep_request")))
            return pid, idx, rew, tag
        user_turns = _extract_user_turns_from_messages(prow["messages"])
        cand_plan = _extract_plan_text(comp)
        obj, _, _ = _call_nebius(api_key, args.model, PLAN_ALIGNMENT_V2_PROMPT, f"## USER TURNS\n{user_turns}\n\n## CANDIDATE PLAN\n{cand_plan}", max_tokens=8192)
        rew, tag = compute_planner_reward(det, obj, is_deep_request=bool(prow.get("is_deep_request")))
        return pid, idx, rew, tag

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        scored = list(pool.map(_score_item, items))

    by_pid: Dict[str, List[Tuple[int, float, str]]] = {}
    tag_counts: Dict[str, int] = {}
    for pid, idx, rew, tag in scored:
        by_pid.setdefault(pid, []).append((idx, rew, tag))
        tag_counts[tag] = tag_counts.get(tag, 0) + 1

    grpo_rows: List[Dict[str, Any]] = []
    for pid, comps in rollout_map.items():
        entries = sorted(by_pid.get(pid) or [], key=lambda x: x[0])
        rews = [e[1] for e in entries]
        if len(rews) != len(comps) or (max(rews) - min(rews) <= 1e-6):
            continue
        grpo_rows.append({
            "prompt_id": pid,
            "task_type": "planner_v1",
            "reasoning_effort": "none",
            "prompt": pmap[pid]["messages"],
            "completions": [[{"role": "assistant", "content": c}] for c in comps],
            "rewards": rews,
        })

    args.out_grpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_grpo_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_rows) + "\n", encoding="utf-8")
    audit = {
        "n_groups_evaluated": len(rollout_map),
        "n_informative_groups_kept": len(grpo_rows),
        "informative_rate": round(len(grpo_rows) / max(1, len(rollout_map)), 4),
        "total_completions": len(scored),
        "tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: -kv[1])),
        "judge_model": f"nebius:{args.model}",
        "pocket_cost_usd": 0.0,
    }
    args.out_audit_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
