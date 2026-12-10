#!/usr/bin/env python3
"""
Comprehensive Competition Leakage & Near-Duplicate Audit (All 3 Roles + Universes + Dates).

Strips the shared NexusTrade SDK API reference block so near-duplicate detection measures
actual user task text rather than shared SDK documentation boilerplate. Checks:
  - Role 1 (Planner V1): Stage-1.6 Planner train, Round-3 Planner pool, & Round-4 guards vs
      `planner_chrono_39`, `planner_val_63`, and optional private fixtures.
  - Role 2 (Executor V6): Stage-1.6 Executor train, Round-2 guards, & Round-4 guards vs
      `exec48` (`test_bakeoff` + `test_chrono[:24]`) on rowId and episode ID.
  - Role 3 (Strategy Author):
      * Universe-A train vs Universe-B Dev vs Universe-C Test ticker disjointness.
      * Temporal disjointness (`<= 2023-12-31` train vs `>= 2024-01-01` held-out test).
      * Exact AND task-body near-duplicate prompt audit across Rounds 2-4 GRPO pools vs
        Blind Test-C: discloses 16/60 verbatim constraint-template copies (Clean-44 = 0 verbatim)
        plus 2/60 parametric near-duplicates (`r2_testC_const_002`, `r2_testC_const_010`;
        Clean-42 authoring subset = 0 verbatim & 0 task-body Jaccard >= 0.70 overlaps).
      * Exact prompt audit of `constraint_obedience_eval_30` vs Stage-2 `stage2_constraints_120.jsonl`
        (disclosing 3/30 exact template overlaps) and `authoring_eval_100` vs Stage-2 `stage2_authoring_500.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(os.environ.get("AURORA_DATA_DIR", str(SCRIPTS_DIR.parent.parent.parent / "halo-competition" / "data")))
DEFAULT_HF_REPO = "austin-starks/nexustrade-aurora-executor-v1"

HELD_OUT_TAG_RX = re.compile(r"\s*\(held-out\s+(?:constraint\s+)?test(?:\s+portfolio)?\s+c-\d+[^)]*\)\s*", flags=re.I)
WORD_RX = re.compile(r"[a-z0-9_]+")

DISCLOSED_TEST_C_VERBATIM_16: Set[str] = {
    "r2_testC_const_000", "r2_testC_const_001", "r2_testC_const_003", "r2_testC_const_004",
    "r2_testC_const_005", "r2_testC_const_006", "r2_testC_const_007", "r2_testC_const_008",
    "r2_testC_const_009", "r2_testC_const_011", "r2_testC_const_012", "r2_testC_const_013",
    "r2_testC_const_014", "r2_testC_const_015", "r2_testC_const_016", "r2_testC_const_017",
}
DISCLOSED_TEST_C_NEAR_DUP_18: Set[str] = DISCLOSED_TEST_C_VERBATIM_16 | {
    "r2_testC_const_002", "r2_testC_const_010",
}
DISCLOSED_CONST30_EXACT_3: Set[str] = {
    "eval_constrained_001", "eval_constrained_030", "eval_constrained_031",
}


def _resolve_optional(root: Path, *candidates: str) -> Optional[Path]:
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    return None


def _ensure_data_dir(data_dir: Optional[Path], hf_repo: str) -> Path:
    if data_dir is not None and data_dir.exists():
        return data_dir
    if DEFAULT_DATA_DIR.exists():
        return DEFAULT_DATA_DIR
    from huggingface_hub import snapshot_download

    target = data_dir if data_dir is not None else Path("/tmp/aurora_leakage_audit_data")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=hf_repo,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=[
            "stage16/stage16_3role_sft_train.jsonl",
            "stage16/stage16_3role_sft_manifest.jsonl",
            "stage16/planner_v1_eval_chrono.jsonl",
            "stage16/planner_v1_eval_val.jsonl",
            "eval_bundle/test_bakeoff.jsonl",
            "eval_bundle/test_chrono.jsonl",
            "eval_bundle/constraint_obedience_eval_30.jsonl",
            "eval_bundle/authoring_eval_100.jsonl",
            "stage2/stage2_constraints_120.jsonl",
            "stage2/stage2_authoring_500.jsonl",
            "round2_v2/data/universes_r2_v2.json",
            "round2_v2/prompts/*.jsonl",
            "round3_v1/prompts/*.jsonl",
            "round4_v1/prompts/*.jsonl",
        ],
    )
    return target


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _extract_task_body(p: str) -> str:
    """Strip shared SDK API reference boilerplate and trailing held-out tag to isolate user task text."""
    text = p or ""
    m = re.search(r"(Available masked assets.*)", text, flags=re.S)
    if m:
        body = m.group(1)
    elif "SDK API (" in text:
        body = text.split("SDK API (", 1)[0]
    else:
        body = text
    body = HELD_OUT_TAG_RX.sub(" ", body)
    return _norm(body)


def _tokens(s: str) -> Set[str]:
    return set(WORD_RX.findall(s))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _user_turns(msgs: List[Dict[str, Any]]) -> List[str]:
    return [_norm(str(m.get("content") or "")) for m in msgs if m.get("role") == "user" and _norm(str(m.get("content") or ""))]


def _ep_from_rowid(rid: str) -> str:
    return str(rid or "").split("#")[0].strip()


def _near_dup_audit(
    eval_rows: List[Dict[str, Any]],
    train_texts: List[str],
    jaccard_threshold: float = 0.70,
) -> Dict[str, Any]:
    train_exact = {_norm(t) for t in train_texts if _norm(t)}
    train_bodies = [_extract_task_body(t) for t in train_texts if _extract_task_body(t)]
    train_body_set = set(train_bodies)
    train_toks = [_tokens(b) for b in train_bodies if _tokens(b)]

    exact_raw_ids: List[str] = []
    verbatim_body_ids: List[str] = []
    jaccard_hits: List[Dict[str, Any]] = []
    clean_no_verbatim_ids: List[str] = []
    clean_no_neardup_ids: List[str] = []
    max_clean_jacc = 0.0

    for idx, r in enumerate(eval_rows):
        pid = str(r.get("prompt_id") or r.get("id") or f"row_{idx}")
        raw = str(r.get("prompt") or "")
        nrm = _norm(raw)
        body = _extract_task_body(raw)
        toks = _tokens(body)

        is_ex = nrm in train_exact
        is_vb = body in train_body_set
        best_j = 0.0
        if toks:
            for tt in train_toks:
                j = _jaccard(toks, tt)
                if j > best_j:
                    best_j = j
                    if best_j >= 0.9999:
                        break
        is_j = best_j >= jaccard_threshold

        if is_ex:
            exact_raw_ids.append(pid)
        if is_vb:
            verbatim_body_ids.append(pid)
        if is_j:
            jaccard_hits.append({"prompt_id": pid, "max_task_body_jaccard": round(best_j, 4)})
        if not (is_ex or is_vb):
            clean_no_verbatim_ids.append(pid)
        if not (is_ex or is_vb or is_j):
            clean_no_neardup_ids.append(pid)
            if best_j > max_clean_jacc:
                max_clean_jacc = best_j

    return {
        "eval_n": len(eval_rows),
        "exact_raw_overlap_n": len(exact_raw_ids),
        "verbatim_task_body_overlap_n": len(verbatim_body_ids),
        "jaccard_ge_threshold_n": len(jaccard_hits),
        "jaccard_threshold": jaccard_threshold,
        "clean_no_verbatim_n": len(clean_no_verbatim_ids),
        "clean_no_neardup_n": len(clean_no_neardup_ids),
        "max_jaccard_among_clean_no_neardup": round(max_clean_jacc, 4),
        "verbatim_overlap_prompt_ids": sorted(verbatim_body_ids),
        "jaccard_overlap_prompt_ids": sorted({h["prompt_id"] for h in jaccard_hits}),
        "jaccard_overlap_details": sorted(jaccard_hits, key=lambda x: (-x["max_task_body_jaccard"], x["prompt_id"])),
        "clean_no_verbatim_prompt_ids": clean_no_verbatim_ids,
        "clean_no_neardup_prompt_ids": clean_no_neardup_ids,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit exact and task-body near-duplicate train/eval overlap across all 3 Aurora-R1 roles.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Local dataset dir (downloads public HF dataset if omitted and local dir absent).")
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Public HF dataset repo ID.")
    ap.add_argument("--private-fixture", type=Path, default=None, help="Optional extra private fixture JSON to include in Role-1 overlap check.")
    ap.add_argument("--jaccard-threshold", type=float, default=0.70, help="Task-body word-token Jaccard threshold for near-duplicate prompt detection.")
    ap.add_argument(
        "--allow-disclosed-template-overlaps",
        action="store_true",
        help="Exit 0 if all core disjointness checks (including Clean-42) pass and prompt-template overlaps match the disclosed 16 verbatim / 18 near-dup Test-C + 3 exact const30 IDs.",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON audit report.")
    args = ap.parse_args()

    data_dir = _ensure_data_dir(args.data_dir, args.hf_repo)
    report: Dict[str, Any] = {
        "checks": {},
        "all_passed_strict": True,
        "core_disjointness_and_clean42_passed": True,
        "disclosed_prompt_template_overlaps_match": True,
    }

    def _rec(name: str, ok: bool, detail: Dict[str, Any], core: bool = True) -> None:
        report["checks"][name] = {"pass": bool(ok), "core": core, **detail}
        if not ok:
            report["all_passed_strict"] = False
            if core:
                report["core_disjointness_and_clean42_passed"] = False

    def _load_any(*cands: str) -> List[Dict[str, Any]]:
        p = _resolve_optional(data_dir, *cands)
        return _load_jsonl(p) if p is not None else []

    # --- 1. Role 1: Planner V1 ---
    s16_train = _load_any("stage16/stage16_3role_sft_train.jsonl")
    s16_man = _load_any("stage16/stage16_3role_sft_manifest.jsonl")
    r3_pool = _load_any("stage16/round3_planner_grpo/planner_grpo_prompts_200.jsonl", "round3_v1/prompts/round3_plan_exec_prompts_220.jsonl")
    p_chrono = _load_any("stage16/planner_v1_eval_chrono.jsonl")
    p_val = _load_any("stage16/planner_v1_eval_val.jsonl")
    p_fx = json.loads(args.private_fixture.read_text(encoding="utf-8"))["fixtures"] if (args.private_fixture and args.private_fixture.exists()) else []

    eval_p_sigs: Set[str] = set()
    for r in p_chrono + p_val:
        ut = _user_turns(r["messages"][:-1])
        if ut:
            eval_p_sigs |= {ut[0], ut[-1]}
    for fx in p_fx:
        ut = [_norm(t) for t in (fx.get("userTurns") or []) if _norm(t)]
        if ut:
            eval_p_sigs |= {ut[0], ut[-1]}

    s16_p_ov = 0
    for t, m in zip(s16_train, s16_man):
        if "planner" in str(m.get("task_type") or ""):
            ut = _user_turns(t["messages"][:-1])
            if ut and ({ut[0], ut[-1]} & eval_p_sigs):
                s16_p_ov += 1
    _rec("role1_stage16_vs_planner_evals", s16_p_ov == 0, {"overlap_rows": s16_p_ov, "eval_sigs": len(eval_p_sigs)})

    r3_p_ov = 0
    for r in r3_pool:
        ut = _user_turns(r.get("messages") or [])
        if ut and ({ut[0], ut[-1]} & eval_p_sigs):
            r3_p_ov += 1
    _rec("role1_round3_pool_vs_planner_evals", r3_p_ov == 0, {"pool_n": len(r3_pool), "overlap_rows": r3_p_ov})

    # --- 2. Role 2: Executor V6 ---
    exec_eval_b = _load_any("releases/2026-12-01-v6/public/test_bakeoff.jsonl", "eval_bundle/test_bakeoff.jsonl", "test_bakeoff.jsonl")
    exec_eval_c = _load_any("releases/2026-12-01-v6/public/test_chrono.jsonl", "eval_bundle/test_chrono.jsonl", "test_chrono.jsonl")[:24]
    exec_eval_rows = exec_eval_b + exec_eval_c
    eval_e_rids = {str(r.get("rowId")) for r in exec_eval_rows if r.get("rowId")}
    eval_e_eps = {_ep_from_rowid(r.get("rowId") or "") for r in exec_eval_rows if r.get("rowId")}

    r2_train = _load_any("round2/round2_train_prompts_v2.jsonl", "round2_v2/prompts/round2_train_prompts_v2.jsonl")
    r2_exec = [r for r in r2_train if r.get("task_type") == "executor_guard"]
    r2_e_ov_rid = sum(1 for r in r2_exec if str(r.get("rowId")) in eval_e_rids)
    r2_e_ov_ep = sum(1 for r in r2_exec if _ep_from_rowid(r.get("rowId") or "") in eval_e_eps)
    _rec("role2_round2_guards_vs_exec48", r2_e_ov_rid == 0 and r2_e_ov_ep == 0, {
        "n_guards": len(r2_exec), "overlap_rowid": r2_e_ov_rid, "overlap_ep": r2_e_ov_ep, "exec48_n": len(exec_eval_rows),
    })

    s16_e_rids = [str(m.get("rowId") or "") for m in s16_man if "executor" in str(m.get("task_type") or "")]
    s16_e_ov_rid = sum(1 for rid in s16_e_rids if rid in eval_e_rids)
    s16_e_ov_ep = sum(1 for rid in s16_e_rids if rid and _ep_from_rowid(rid) in eval_e_eps)
    _rec("role2_stage16_vs_exec48", s16_e_ov_rid == 0 and s16_e_ov_ep == 0, {
        "n_s16_exec": len(s16_e_rids), "overlap_rowid": s16_e_ov_rid, "overlap_ep": s16_e_ov_ep,
    })

    # --- 3. Role 3: Ticker Universes (A vs B vs C) & Temporal Split ---
    u_path = _resolve_optional(data_dir, "round2/universes_r2_v2.json", "round2_v2/data/universes_r2_v2.json")
    ub_uc: Set[str] = set()
    if u_path is not None:
        u = json.loads(u_path.read_text(encoding="utf-8"))
        ua = set(u.get("universe_a_etfs") or []) | set(u.get("universe_a_stocks") or [])
        ub = set(u.get("universe_b_etfs") or []) | set(u.get("universe_b_stocks") or [])
        uc = set(u.get("universe_c_stocks") or [])
        ub_uc = ub | uc
        ab, ac, bc = sorted(ua & ub), sorted(ua & uc), sorted(ub & uc)
        _rec("role3_ticker_universe_disjointness", len(ab) == 0 and len(ac) == 0 and len(bc) == 0 and len(ua) > 0 and len(ub) > 0 and len(uc) > 0, {
            "A_n": len(ua), "B_n": len(ub), "C_n": len(uc), "A_cap_B": ab, "A_cap_C": ac, "B_cap_C": bc,
        })

    dev_b = _load_any("round2/round2_eval_dev_universe_b_v2.jsonl", "round2_v2/prompts/round2_eval_dev_universe_b_v2.jsonl")
    uni_c = _load_any("round2/round2_eval_test_universe_c_pit2024_v2.jsonl", "round2_v2/prompts/round2_eval_test_universe_c_pit2024_v2.jsonl")
    r3_r3 = _load_any("round3/round3_role3_prompts_240.jsonl", "round3_v1/prompts/round3_role3_prompts_240.jsonl")
    r4_r3 = _load_any("round4/round4_role3_prompts_360.jsonl", "round4_v1/prompts/round4_role3_prompts_360.jsonl")
    r4_guards = _load_any("round4/round4_guard_prompts_90.jsonl", "round4_v1/prompts/round4_guard_prompts_90.jsonl")

    def _w_bounds(rows: List[Dict[str, Any]]) -> Tuple[str, str]:
        starts, ends = [], []
        for r in rows:
            for w in r.get("windows") or []:
                if isinstance(w, list) and len(w) >= 2:
                    starts.append(str(w[0]))
                    ends.append(str(w[1]))
                elif isinstance(w, dict):
                    starts.append(str(w.get("start", "")))
                    ends.append(str(w.get("end", "")))
        return (min(starts) if starts else ""), (max(ends) if ends else "")

    _, r2_max_end = _w_bounds(r2_train)
    _, r3_max_end = _w_bounds(r3_r3)
    _, r4_max_end = _w_bounds(r4_r3)
    dev_b_min_start, _ = _w_bounds(dev_b)
    uni_c_min_start, _ = _w_bounds(uni_c)
    train_max_end = max([d for d in (r2_max_end, r3_max_end, r4_max_end) if d] or [""])
    _rec(
        "role3_temporal_train_vs_eval_split",
        bool(train_max_end) and train_max_end <= "2023-12-31" and dev_b_min_start >= "2024-01-01" and uni_c_min_start >= "2024-01-01",
        {
            "r2_train_max_end": r2_max_end, "r3_train_max_end": r3_max_end, "r4_train_max_end": r4_max_end,
            "devB_min_start": dev_b_min_start, "uniC_min_start": uni_c_min_start,
        },
    )

    if r4_r3:
        r4_tickers: Set[str] = set()
        for r in r4_r3:
            for v in (r.get("ticker_map") or {}).values():
                r4_tickers.add(str(v))
        _rec(
            "role3_r4_tickers_and_dates_disjoint",
            len(r4_tickers & ub_uc) == 0 and r4_max_end <= "2023-12-31",
            {
                "r4_n": len(r4_r3),
                "r4_max_end": r4_max_end,
                "overlap_ub_uc_tickers": sorted(r4_tickers & ub_uc),
            },
        )

    if r4_guards:
        r4_p_ov = 0
        r4_e_ov_rid = 0
        r4_e_ov_ep = 0
        for r in r4_guards:
            if r.get("task_type") == "planner_v1":
                ut = _user_turns(r.get("messages") or [])
                if ut and ({ut[0], ut[-1]} & eval_p_sigs):
                    r4_p_ov += 1
            elif r.get("task_type") == "executor_guard":
                rid = str(r.get("rowId") or "")
                if rid in eval_e_rids:
                    r4_e_ov_rid += 1
                if rid and _ep_from_rowid(rid) in eval_e_eps:
                    r4_e_ov_ep += 1
        _rec(
            "roles1_2_r4_guards_vs_evals",
            r4_p_ov == 0 and r4_e_ov_rid == 0 and r4_e_ov_ep == 0,
            {
                "r4_guards_n": len(r4_guards),
                "planner_overlap": r4_p_ov,
                "exec_overlap_rowid": r4_e_ov_rid,
                "exec_overlap_ep": r4_e_ov_ep,
            },
        )

    # --- 4. Role 3: Exact & Task-Body Near-Duplicate Prompt Audit (Rounds 2-4 vs Test-C) ---
    all_grpo_role3_texts = (
        [str(r.get("prompt") or "") for r in r2_train if r.get("task_type") != "executor_guard" and r.get("prompt")]
        + [str(r.get("prompt") or "") for r in r3_r3 if r.get("prompt")]
        + [str(r.get("prompt") or "") for r in r4_r3 if r.get("prompt")]
    )
    tc_nd = _near_dup_audit(uni_c, all_grpo_role3_texts, jaccard_threshold=args.jaccard_threshold)
    _rec(
        "role3_testC_all60_near_duplicate_prompts",
        tc_nd["verbatim_task_body_overlap_n"] == 0 and tc_nd["jaccard_ge_threshold_n"] == 0,
        {
            "grpo_role3_train_texts": len(all_grpo_role3_texts),
            **{k: v for k, v in tc_nd.items() if k not in ("clean_no_verbatim_prompt_ids", "clean_no_neardup_prompt_ids")},
            "note": (
                "16/60 Test-C constraint prompts are verbatim template copies of Rounds 2-4 prompts with a trailing "
                "'(Held-out constraint test C-NN...)' tag (Clean-44 has 0 verbatim copies). The other 2 constraint "
                "prompts (const_002, const_010) are parametric near-duplicates (Jaccard 0.947/0.973). All 42 authoring "
                "prompts (Clean-42) have 0 verbatim and 0 Jaccard>=0.70 overlaps (max Jaccard 0.667). All 60 prompts "
                "use unseen Universe-C stocks and unseen 2024-2026 market data."
            ),
        },
        core=False,
    )
    _rec(
        "role3_testC_clean42_strict_disjoint",
        tc_nd["clean_no_neardup_n"] == 42 and tc_nd["max_jaccard_among_clean_no_neardup"] < args.jaccard_threshold,
        {
            "clean42_n": tc_nd["clean_no_neardup_n"],
            "clean44_n": tc_nd["clean_no_verbatim_n"],
            "max_task_body_jaccard_in_clean42": tc_nd["max_jaccard_among_clean_no_neardup"],
        },
        core=True,
    )
    if (
        set(tc_nd["verbatim_overlap_prompt_ids"]) != DISCLOSED_TEST_C_VERBATIM_16
        or set(tc_nd["jaccard_overlap_prompt_ids"]) != DISCLOSED_TEST_C_NEAR_DUP_18
    ):
        report["disclosed_prompt_template_overlaps_match"] = False

    # --- 5. Role 3: const30 vs Stage-2 constraints_120 & authoring_eval_100 vs Stage-2 authoring_500 ---
    c30 = _load_any("eval/constraint_obedience_eval_30.jsonl", "eval_bundle/constraint_obedience_eval_30.jsonl")
    s2_c120 = _load_any("stage2/stage2_constraints_120.jsonl")
    if c30 and s2_c120:
        c30_nd = _near_dup_audit(c30, [str(r.get("prompt") or "") for r in s2_c120 if r.get("prompt")], jaccard_threshold=args.jaccard_threshold)
        _rec(
            "role3_const30_vs_stage2_constraints120",
            c30_nd["verbatim_task_body_overlap_n"] == 0,
            {
                "stage2_constraints_n": len(s2_c120),
                "eval_n": c30_nd["eval_n"],
                "exact_raw_overlap_n": c30_nd["exact_raw_overlap_n"],
                "verbatim_task_body_overlap_n": c30_nd["verbatim_task_body_overlap_n"],
                "verbatim_overlap_prompt_ids": c30_nd["verbatim_overlap_prompt_ids"],
                "note": "3/30 const30 prompts exactly match stage2_constraints_120.jsonl and are explicitly disclosed.",
            },
            core=False,
        )
        if set(c30_nd["verbatim_overlap_prompt_ids"]) != DISCLOSED_CONST30_EXACT_3:
            report["disclosed_prompt_template_overlaps_match"] = False

    auth100 = _load_any("eval/authoring_eval_100.jsonl", "eval_bundle/authoring_eval_100.jsonl")
    s2_a500 = _load_any("stage2/stage2_authoring_500.jsonl")
    if auth100 and s2_a500:
        s2_a500_texts = [str(r.get("prompt") or "") for r in s2_a500 if r.get("prompt")]
        a100_nd = _near_dup_audit(auth100, s2_a500_texts, jaccard_threshold=args.jaccard_threshold)
        _rec(
            "role3_authoring100_vs_stage2_authoring500",
            a100_nd["verbatim_task_body_overlap_n"] == 0,
            {
                "stage2_authoring_prompt_n": len(s2_a500_texts),
                "eval_n": a100_nd["eval_n"],
                "exact_raw_overlap_n": a100_nd["exact_raw_overlap_n"],
                "verbatim_task_body_overlap_n": a100_nd["verbatim_task_body_overlap_n"],
                "jaccard_ge_threshold_n": a100_nd["jaccard_ge_threshold_n"],
                "note": (
                    "0 verbatim prompt overlap between authoring_eval_100 and Stage-2 authoring_500; "
                    "authoring_eval_100 was monitored during Round 2-3 development (disclosed)."
                ),
            },
            core=True,
        )

    out_path = args.out_json or (data_dir / "stage16" / "competition_leakage_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if report["all_passed_strict"]:
        return 0
    if args.allow_disclosed_template_overlaps and report["core_disjointness_and_clean42_passed"] and report["disclosed_prompt_template_overlaps_match"]:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
