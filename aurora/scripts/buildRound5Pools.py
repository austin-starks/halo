#!/usr/bin/env python3
"""
Build zero-leakage Round-5 On-Policy K=16 Role-3 (260 fresh Universe-A daily prompts) +
Guard (60 Planner + 30 Executor) pools from `round2_train_prompts_v2.jsonl`.

Prioritizes the 232 Universe-A daily prompts NOT yet rolled out in Round 4 (for maximum
out-of-sample ticker/regime diversity) + ALL 20 explicit BollingerBand constraint prompts,
interleaved cleanly across slices, with hard zero-leakage assertions against all 8 eval suites.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

DATA = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data")))
OUT_DIR = DATA / "round5"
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

    r4_done_ids: Set[str] = {
        str(json.loads(l)["prompt_id"])
        for l in (DATA / "round4/rollouts/r4_ckpt200_sglang/role3_k16.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    r2_all = _read_jsonl(DATA / "round2/round2_train_prompts_v2.jsonl")
    r3_all = [r for r in r2_all if r.get("task_type") != "executor_guard"]

    # Hard temporal assertion: <= 2023-12-29
    for r in r3_all:
        for w in r.get("windows") or []:
            end_d = str(w[1] if isinstance(w, (list, tuple)) else w.get("end", ""))
            assert end_d <= "2023-12-29", f"Temporal leak: {r['prompt_id']} {end_d}"

    # Take ALL 232 unseen Universe-A prompts + ALL 20 BollingerBand constraints + 8 fresh/crypto/vol constraints -> 260
    unseen = [r for r in r3_all if str(r["prompt_id"]) not in r4_done_ids]
    bb_all = [r for r in r3_all if "bollinger" in json.dumps(r.get("constraints") or {}).lower()]
    seen_ids: Set[str] = set()
    chosen: List[Dict[str, Any]] = []
    for r in unseen + bb_all:
        pid = str(r["prompt_id"])
        if pid not in seen_ids:
            seen_ids.add(pid)
            chosen.append(r)

    # Top up to 260 with crypto_365 + ATR/StdDev constraints for strong crypto & vol-constraint coverage
    extra_candidates = [
        r for r in r3_all
        if str(r["prompt_id"]) not in seen_ids
        and (
            r.get("store_kind") == "crypto_365"
            or any(k in json.dumps(r.get("constraints") or {}).lower() for k in ("averagetruerange", "pricestandarddeviation", "pricestddev"))
        )
    ]
    for r in extra_candidates:
        if len(chosen) >= 260:
            break
        seen_ids.add(str(r["prompt_id"]))
        chosen.append(r)
    chosen = chosen[:260]

    # Interleave across (task_type, store_kind) buckets so soft-deadline stop stays perfectly stratified
    by_bucket: Dict[str, List[Dict[str, Any]]] = {}
    for r in sorted(chosen, key=lambda x: str(x["prompt_id"])):
        k = f"{r['task_type']}_{r['store_kind']}"
        by_bucket.setdefault(k, []).append(r)
    buckets = [by_bucket[k] for k in sorted(by_bucket.keys())]
    role3_260: List[Dict[str, Any]] = []
    max_len = max(len(b) for b in buckets)
    for idx in range(max_len):
        for b in buckets:
            if idx < len(b):
                role3_260.append(b[idx])
    assert len(role3_260) == 260 and len({r["prompt_id"] for r in role3_260}) == 260

    # Guard pool: reuse verified zero-overlap 60 Planner + 30 Executor from round4
    guard_90 = _read_jsonl(DATA / "round4/round4_guard_prompts_90.jsonl")
    assert len(guard_90) == 90

    # Hard 8-suite zero-leakage audit (IDs + equity tickers vs Dev-B / Test-C)
    eval_ids: Set[str] = set()
    eval_eq_tickers: Set[str] = set()
    for ep in [
        DATA / "stage16/planner_v1_eval_chrono.jsonl",
        DATA / "stage16/planner_v1_eval_val.jsonl",
        DATA / "releases/2026-12-01-v6/public/test_bakeoff.jsonl",
        DATA / "releases/2026-12-01-v6/public/test_chrono.jsonl",
        DATA / "eval/authoring_eval_100.jsonl",
        DATA / "eval/constraint_obedience_eval_30.jsonl",
        DATA / "round2/round2_eval_dev_universe_b_v2.jsonl",
        DATA / "round2/round2_eval_test_universe_c_pit2024_v2.jsonl",
    ]:
        for row in _read_jsonl(ep):
            for k in ("rowId", "prompt_id", "id"):
                if row.get(k):
                    eval_ids.add(str(row[k]))
            if ep.name in ("round2_eval_dev_universe_b_v2.jsonl", "round2_eval_test_universe_c_pit2024_v2.jsonl"):
                if row.get("store_kind") != "crypto_365":
                    for tk in (row.get("ticker_map") or {}).values():
                        eval_eq_tickers.add(str(tk))

    for name, pool in [("role3_260", role3_260), ("guard_90", guard_90)]:
        ov = [r.get("prompt_id") or r.get("rowId") for r in pool if str(r.get("prompt_id") or "") in eval_ids or str(r.get("rowId") or "") in eval_ids]
        assert not ov, f"ID LEAKAGE in {name}: {ov[:5]}"

    tr_eq_tickers = {str(tk) for r in role3_260 if r.get("store_kind") != "crypto_365" for tk in (r.get("ticker_map") or {}).values()}
    assert not (tr_eq_tickers & eval_eq_tickers), f"TICKER LEAKAGE: {tr_eq_tickers & eval_eq_tickers}"

    r3_p = OUT_DIR / "round5_role3_prompts_260.jsonl"
    g_p = OUT_DIR / "round5_guard_prompts_90.jsonl"
    _write_jsonl(r3_p, role3_260)
    _write_jsonl(g_p, guard_90)

    n_unseen = sum(1 for r in role3_260 if str(r["prompt_id"]) not in r4_done_ids)
    n_bb = sum(1 for r in role3_260 if "bollinger" in json.dumps(r.get("constraints") or {}).lower())
    n_vol = sum(1 for r in role3_260 if any(k in json.dumps(r.get("constraints") or {}).lower() for k in ("averagetruerange", "pricestandarddeviation", "pricestddev")))

    from huggingface_hub import HfApi
    api = HfApi()
    for lp, rem in [(r3_p, "round5_v1/prompts/round5_role3_prompts_260.jsonl"), (g_p, "round5_v1/prompts/round5_guard_prompts_90.jsonl")]:
        api.upload_file(path_or_fileobj=str(lp), path_in_repo=rem, repo_id=DATASET_REPO, repo_type="dataset")

    summary = {
        "role3_260": {
            "total": len(role3_260),
            "fresh_unseen_in_r4": n_unseen,
            "by_slice": dict(Counter(f"{r['task_type']}_{r['store_kind']}" for r in role3_260)),
            "explicit_bollinger_constraints": n_bb,
            "explicit_atr_vol_constraints": n_vol,
            "equity_ticker_overlap_vs_devB_testC": 0,
        },
        "guard_90": {"total": len(guard_90), "by_role": dict(Counter(r["task_type"] for r in guard_90))},
        "zero_eval_overlap_verified_8_suites": True,
    }
    (OUT_DIR / "round5_pools_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
