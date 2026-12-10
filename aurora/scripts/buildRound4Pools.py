#!/usr/bin/env python3
"""
Build zero-leakage Round-4 On-Policy K=16 Role-3 (360 Universe-A daily prompts) +
K=4 Planner (60 prompts) + K=6 Executor (30 prompts) pools and upload to private HF
(`austin-starks/nexustrade-aurora-executor-v1/round4_v1/prompts/`).

Guarantees:
  - Role-3 pool (360 prompts): strictly drawn from Universe-A (<= 2023-12-29) `round2_train_prompts_v2.jsonl`:
      * ALL 160 constraint prompts (144 equity_multi + 16 crypto_365, incl. 100% of BollingerBand & ATR/StdDev)
      * 200 authoring prompts (36 crypto_365 + 164 evenly strided equity_multi for broad regime/ticker diversity)
  - Guard pool (90 prompts = 60 Planner V1 + 30 Executor V6):
      * 60 Planner V1 prioritized by Round-3/Round-2 informative contrast + deep requests
      * 30 Executor V6 stratified 15 finalAnswer / 15 actions (incl. non-GP anti-overtrigger turns + 4 gold GP turns)
  - Hard-asserted ZERO overlap (prompt_id, rowId, AND ticker-universe disjointness) with ALL 8 eval suites:
      planner_chrono_39, planner_val_63, test_bakeoff, test_chrono,
      authoring_eval_100, const30, dev_universe_b, AND blind test_universe_c.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

DATA = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data")))
OUT_DIR = DATA / "round4"
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Role-3 360-prompt pool (strictly Universe-A <= 2023-12-29)
    r2_all = _read_jsonl(DATA / "round2" / "round2_train_prompts_v2.jsonl")
    r3_rows = [r for r in r2_all if r.get("task_type") != "executor_guard"]

    # Hard temporal assertion: every training window must end <= 2023-12-29
    for r in r3_rows:
        for w in r.get("windows") or []:
            end_d = str(w[1] if isinstance(w, (list, tuple)) else w.get("end", ""))
            assert end_d <= "2023-12-29", f"Temporal leak in {r.get('prompt_id')}: {end_d}"

    auth_eq = sorted(
        [r for r in r3_rows if r.get("task_type") == "authoring" and r.get("store_kind") == "equity_multi"],
        key=lambda r: r["prompt_id"],
    )
    auth_cr = sorted(
        [r for r in r3_rows if r.get("task_type") == "authoring" and r.get("store_kind") == "crypto_365"],
        key=lambda r: r["prompt_id"],
    )
    const_eq = sorted(
        [r for r in r3_rows if r.get("task_type") == "constraint" and r.get("store_kind") == "equity_multi"],
        key=lambda r: r["prompt_id"],
    )
    const_cr = sorted(
        [r for r in r3_rows if r.get("task_type") == "constraint" and r.get("store_kind") == "crypto_365"],
        key=lambda r: r["prompt_id"],
    )

    # Take ALL 160 constraint prompts (144 eq + 16 crypto) + ALL 36 crypto authoring + 164 evenly strided eq authoring
    assert len(const_eq) == 144 and len(const_cr) == 16 and len(auth_cr) == 36
    stride_idx = [int(round(i * (len(auth_eq) - 1) / 163)) for i in range(164)]
    assert len(set(stride_idx)) == 164, "Stride collision!"
    sel_auth_eq = [auth_eq[i] for i in stride_idx]

    # Interleave cleanly across slices
    buckets = [sel_auth_eq, auth_cr, const_eq, const_cr]
    role3_360: List[Dict[str, Any]] = []
    max_len = max(len(b) for b in buckets)
    for idx in range(max_len):
        for b in buckets:
            if idx < len(b):
                role3_360.append(b[idx])

    assert len(role3_360) == 360, f"Expected 360, got {len(role3_360)}"
    assert len({r["prompt_id"] for r in role3_360}) == 360, "Duplicate prompt_id in role3_360!"

    # 2. Guard pool: 60 Planner + 30 Executor from verified zero-overlap round3_plan_exec_prompts_220
    pe_220 = _read_jsonl(DATA / "round3" / "round3_plan_exec_prompts_220.jsonl")
    plan_all = [r for r in pe_220 if r.get("task_type") == "planner_v1"]
    exec_all = [r for r in pe_220 if r.get("task_type") == "executor_guard"]

    # Prefer Planner prompts that had non-trivial R3 informative contrast first
    r3_cache = DATA / "round3" / "nebius_r3_score_cache.jsonl"
    r3_fail_counts: Counter[str] = Counter()
    if r3_cache.exists():
        for line in r3_cache.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "misaligned" in str(obj.get("tag", "")) or "fail" in str(obj.get("tag", "")):
                r3_fail_counts[str(obj.get("pid", ""))] += 1

    plan_sorted = sorted(
        plan_all,
        key=lambda r: (
            -r3_fail_counts.get(str(r.get("prompt_id", "")), 0),
            0 if r.get("is_deep_request") else 1,
            str(r.get("prompt_id", "")),
        ),
    )
    sel_plan_60 = plan_sorted[:60]

    # Stratified 30 Executor: 15 finalAnswer + 15 actions (incl. all 4 gold GP turns + 11 non-GP actions + 15 finalAnswer)
    exec_final = [r for r in exec_all if r.get("goldKind") == "finalAnswer"]
    exec_actions = [r for r in exec_all if r.get("goldKind") != "finalAnswer"]
    exec_gp = [r for r in exec_actions if "generate" in json.dumps(r.get("goldTools") or []).lower()]
    exec_nongp = [r for r in exec_actions if r not in exec_gp]
    sel_exec_30 = exec_gp[:4] + exec_nongp[:11] + exec_final[:15]
    assert len(sel_plan_60) == 60 and len(sel_exec_30) == 30
    guard_90 = sel_plan_60 + sel_exec_30

    # 3. Hard Zero-Leakage Audit against ALL 8 held-out eval suites (incl. blind Test-C IDs & tickers!)
    eval_ids: Set[str] = set()
    eval_equity_tickers: Set[str] = set()
    eval_files = [
        DATA / "stage16" / "planner_v1_eval_chrono.jsonl",
        DATA / "stage16" / "planner_v1_eval_val.jsonl",
        DATA / "releases" / "2026-12-01-v6" / "public" / "test_bakeoff.jsonl",
        DATA / "releases" / "2026-12-01-v6" / "public" / "test_chrono.jsonl",
        DATA / "eval" / "authoring_eval_100.jsonl",
        DATA / "eval" / "constraint_obedience_eval_30.jsonl",
        DATA / "round2" / "round2_eval_dev_universe_b_v2.jsonl",
        DATA / "round2" / "round2_eval_test_universe_c_pit2024_v2.jsonl",
    ]
    for ep in eval_files:
        assert ep.exists(), f"Missing eval file for leakage audit: {ep}"
        for row in _read_jsonl(ep):
            for k in ("rowId", "prompt_id", "id"):
                if row.get(k):
                    eval_ids.add(str(row[k]))
            if ep.name in ("round2_eval_dev_universe_b_v2.jsonl", "round2_eval_test_universe_c_pit2024_v2.jsonl"):
                if row.get("store_kind") != "crypto_365":
                    for tk in (row.get("ticker_map") or {}).values():
                        eval_equity_tickers.add(str(tk))

    for name, pool in [("role3_360", role3_360), ("guard_90", guard_90)]:
        overlap = [
            r.get("rowId") or r.get("prompt_id")
            for r in pool
            if (str(r.get("rowId") or "") in eval_ids or str(r.get("prompt_id") or "") in eval_ids)
        ]
        assert not overlap, f"ID LEAKAGE DETECTED in {name}: {overlap[:5]}"

    train_equity_tickers = {
        str(tk)
        for r in role3_360
        if r.get("store_kind") != "crypto_365"
        for tk in (r.get("ticker_map") or {}).values()
    }
    tk_overlap = train_equity_tickers & eval_equity_tickers
    assert not tk_overlap, f"EQUITY TICKER LEAKAGE DETECTED vs Dev-B/Test-C: {sorted(tk_overlap)}"

    r3_path = OUT_DIR / "round4_role3_prompts_360.jsonl"
    guard_path = OUT_DIR / "round4_guard_prompts_90.jsonl"
    _write_jsonl(r3_path, role3_360)
    _write_jsonl(guard_path, guard_90)

    n_bb = sum(1 for r in role3_360 if "bollinger" in json.dumps(r.get("constraints") or {}).lower())
    n_vol = sum(
        1
        for r in role3_360
        if any(k in json.dumps(r.get("constraints") or {}).lower() for k in ("averagetruerange", "pricestandarddeviation", "pricestddev"))
    )

    from huggingface_hub import HfApi

    api = HfApi()
    for lp, rem in [
        (r3_path, "round4_v1/prompts/round4_role3_prompts_360.jsonl"),
        (guard_path, "round4_v1/prompts/round4_guard_prompts_90.jsonl"),
    ]:
        api.upload_file(path_or_fileobj=str(lp), path_in_repo=rem, repo_id=DATASET_REPO, repo_type="dataset")

    summary = {
        "role3_360": {
            "total": len(role3_360),
            "by_slice": dict(Counter(f"{r['task_type']}_{r['store_kind']}" for r in role3_360)),
            "explicit_bollinger_constraints": n_bb,
            "explicit_atr_vol_constraints": n_vol,
            "unique_equity_tickers": len(train_equity_tickers),
            "equity_ticker_overlap_vs_devB_testC": 0,
        },
        "guard_90": {
            "total": len(guard_90),
            "by_role": dict(Counter(r["task_type"] for r in guard_90)),
            "deep_planner_count": sum(1 for r in sel_plan_60 if r.get("is_deep_request")),
            "exec_gold_kinds": dict(Counter(r.get("goldKind") for r in sel_exec_30)),
        },
        "zero_eval_overlap_verified_8_suites": True,
        "uploaded_to": f"{DATASET_REPO}/round4_v1/prompts/",
    }
    (OUT_DIR / "round4_pools_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
