#!/usr/bin/env python3
"""
Build a Clean, Leakage-Verified 200-Prompt Role-1 Planner V1 GRPO Rollout Pool.

Selects 200 unique Role-1 Planner prompts from Stage-1.6 training sources (ZERO overlap
on first OR last normalized user turn against `planner_chrono_39`, `planner_val_63`, AND
29 human-labeled reference plans), stratified to over-represent the exact hard failure modes
caught by our Nebius Kimi-K3.1-Pro semantic audit on Stage-1.6:
  - All 26 curated/live-example edge cases (futures proxy gates, CONFIRM gates, persistent
    monitors, vague-shape sweep-vs-direct, dynamic universe lookahead, multi-turn)
  - Deep multi-step research & thesis requests (gold >= 5 steps)
  - Multi-turn follow-up requests (preserving Turn 1 deliverables!)
  - Ambiguous/underspecified asks, options/crypto/event-contract asks, and portfolio reviews

Output: `data/stage16/round3_planner_grpo/planner_grpo_prompts_200.jsonl`
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
STAGE16_DIR = ROOT / "data" / "stage16"
OUT_DIR = STAGE16_DIR / "round3_planner_grpo"
PLAN_FIXTURES_PATH = Path(
    os.environ.get("AURORA_PRIVATE_PLAN_FIXTURES", "")
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _user_sigs(msgs: List[Dict[str, Any]]) -> Set[str]:
    us = [_norm(str(m.get("content") or "")) for m in msgs if m.get("role") == "user"]
    us = [u for u in us if u]
    if not us:
        return set()
    sigs = {us[0], us[-1]}
    # Also guard on first-160-char prefix to catch near-duplicate edits
    sigs.add(us[0][:160])
    sigs.add(us[-1][:160])
    return sigs


def _count_steps(assistant_content: str) -> int:
    try:
        obj = json.loads(assistant_content)
        plan = str(obj.get("plan") or "")
    except Exception:
        plan = assistant_content
    return len(re.findall(r"(?m)^\s*\d+\.\s+\*\*", plan))


def _bucket_prompt(msgs: List[Dict[str, Any]], gold_content: str, task_type: str) -> str:
    if task_type in ("stage16_planner_v1_curated", "stage16_planner_v1_live_example"):
        return "curated_edge"
    user_turns = [str(m.get("content") or "") for m in msgs if m.get("role") == "user"]
    joined = " ".join(user_turns).lower()
    if len(user_turns) >= 2:
        return "multi_turn"
    if _count_steps(gold_content) >= 5:
        return "deep_research"
    if any(w in joined for w in ["option", "call", "put", "future", "nq", "es ", "kalshi", "polymarket", "btc", "crypto", "monitor", "watch"]):
        return "specialized_or_risk"
    if len(joined) < 60:
        return "short_or_ambiguous"
    return "standard_strategy_or_review"


def main() -> int:
    train_rows = [json.loads(l) for l in (STAGE16_DIR / "stage16_3role_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = [json.loads(l) for l in (STAGE16_DIR / "stage16_3role_sft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    chrono = [json.loads(l) for l in (STAGE16_DIR / "planner_v1_eval_chrono.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val = [json.loads(l) for l in (STAGE16_DIR / "planner_v1_eval_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fixtures = json.loads(PLAN_FIXTURES_PATH.read_text(encoding="utf-8"))["fixtures"]

    eval_sigs: Set[str] = set()
    for r in chrono + val:
        eval_sigs |= _user_sigs(r["messages"][:-1])
    for fx in fixtures:
        ts = [_norm(t) for t in (fx.get("userTurns") or []) if _norm(t)]
        if ts:
            eval_sigs |= {ts[0], ts[-1], ts[0][:160], ts[-1][:160]}

    by_bucket: Dict[str, List[Dict[str, Any]]] = {}
    seen_keys: Set[str] = set()
    dropped_overlap = 0

    for t, m in zip(train_rows, manifest):
        tt = str(m.get("task_type") or "")
        if "planner" not in tt:
            continue
        prompt_msgs = t["messages"][:-1]
        gold_content = str(t["messages"][-1].get("content") or "")
        sigs = _user_sigs(prompt_msgs)
        if not sigs or (sigs & eval_sigs):
            dropped_overlap += 1
            continue
        dedup_key = hashlib.sha256("||".join(sorted(sigs)).encode("utf-8")).hexdigest()[:16]
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        bucket = _bucket_prompt(prompt_msgs, gold_content, tt)
        gold_steps = _count_steps(gold_content)
        row = {
            "prompt_id": f"r3_planner_{dedup_key}",
            "task_type": "planner_v1",
            "bucket": bucket,
            "source_task_type": tt,
            "rowId": m.get("rowId"),
            "gold_steps": gold_steps,
            "is_deep_request": gold_steps >= 5,
            "messages": prompt_msgs,
            "reasoning_effort": "none",
        }
        by_bucket.setdefault(bucket, []).append(row)

    rng = random.Random(42)
    selected: List[Dict[str, Any]] = []
    # Priority order: keep 100% of curated_edge, multi_turn, deep_research, short_or_ambiguous, specialized_or_risk, then fill to 200
    priority = [
        "curated_edge",
        "multi_turn",
        "deep_research",
        "specialized_or_risk",
        "short_or_ambiguous",
        "standard_strategy_or_review",
    ]
    target_n = 200
    for b in priority:
        items = list(by_bucket.get(b) or [])
        rng.shuffle(items)
        need = target_n - len(selected)
        if need <= 0:
            break
        selected.extend(items[:need])

    # Hard zero-overlap verification on final pool
    for r in selected:
        assert not (_user_sigs(r["messages"]) & eval_sigs), f"LEAKAGE DETECTED in {r['prompt_id']}"
        assert r["messages"][0]["role"] == "system"
        assert any(x["role"] == "user" for x in r["messages"])

    rng.shuffle(selected)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / "planner_grpo_prompts_200.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8")

    bucket_counts: Dict[str, int] = {}
    for r in selected:
        bucket_counts[r["bucket"]] = bucket_counts.get(r["bucket"], 0) + 1
    summary = {
        "total_selected": len(selected),
        "total_clean_candidates": sum(len(v) for v in by_bucket.values()),
        "dropped_eval_overlap": dropped_overlap,
        "verified_zero_overlap_against": ["planner_chrono_39", "planner_val_63", "reference_plans_29"],
        "bucket_counts": bucket_counts,
        "deep_request_count": sum(1 for r in selected if r["is_deep_request"]),
        "out_path": str(out_jsonl),
    }
    (OUT_DIR / "planner_grpo_prompts_200_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
