#!/usr/bin/env python3
"""
Standalone Offline Reproduction of All-60 & Clean-44 Blind Test-C Statistics.

Reads `aurora/results/blind_test_c_per_prompt_9models.json` and deterministically reproduces:
  - 9-model Blind Test-C scoreboard on All-60 prompts (both strict AST-4000 and full-Python microVM)
  - 9-model Blind Test-C scoreboard on the 44 strictly unseen prompts (Clean-44, excluding the 16
    constraint prompts whose template overlapped Rounds 2-4 GRPO training)
  - 50,000-resample paired bootstrap tests (seed=42) vs Aurora-R1 (diff, 95% CI, W-L-T, 2-sided p)
  - Active-only pairwise head-to-head comparisons (removing failure penalties)
  - Cash-gate (`avg_cash > 95%` -> `-2.0`) impact across all 9 models (total gated, traded gated,
    and no-cash-gate rank check)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

DEFAULT_INPUT = Path(__file__).resolve().parent.parent / "results" / "blind_test_c_per_prompt_9models.json"


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 50_000, seed: int = 42) -> Dict[str, Any]:
    diff = a - b
    n = len(diff)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided paired bootstrap p-value (exact percentile-inversion)
    p = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    return {
        "n": n,
        "diff": round(obs, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "p": round(min(1.0, p), 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _summarize_subset(
    prompts: List[Dict[str, Any]],
    models: List[Dict[str, Any]],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    n = len(prompts)
    au_rel = np.array([p["models"]["aurora_r1"]["rel_v3"] for p in prompts], dtype=float)
    au_unc = np.array([p["models"]["aurora_r1"]["uncapped_v2"] for p in prompts], dtype=float)
    au_ncg = np.array([p["models"]["aurora_r1"]["raw_rel_v3_no_cash_gate"] for p in prompts], dtype=float)

    rows_out: List[Dict[str, Any]] = []
    boot_out: Dict[str, Any] = {}
    active_h2h_out: Dict[str, Any] = {}

    for m in models:
        mid = m["id"]
        mrows = [p["models"][mid] for p in prompts]
        act = [r for r in mrows if r["active"]]
        s_act = [r for r in mrows if r["strict_active"]]
        cg = [r for r in mrows if r["cash_gated"]]
        cg_tr = [r for r in cg if r["tr"] > 0]

        rel_arr = np.array([r["rel_v3"] for r in mrows], dtype=float)
        unc_arr = np.array([r["uncapped_v2"] for r in mrows], dtype=float)
        s_rel_arr = np.array([r["strict_rel_v3"] for r in mrows], dtype=float)
        ncg_arr = np.array([r["raw_rel_v3_no_cash_gate"] for r in mrows], dtype=float)

        rows_out.append({
            "id": mid,
            "name": m["name"],
            "n": n,
            "strict_active_n": len(s_act),
            "strict_active_pct": round(100.0 * len(s_act) / n, 2),
            "strict_rel_v3": round(float(np.mean(s_rel_arr)), 4),
            "microvm_active_n": len(act),
            "microvm_active_pct": round(100.0 * len(act) / n, 2),
            "rel_v3": round(float(np.mean(rel_arr)), 4),
            "uncapped_v2": round(float(np.mean(unc_arr)), 4),
            "no_cash_gate_rel_v3": round(float(np.mean(ncg_arr)), 4),
            "cash_gated_n": len(cg),
            "cash_gated_traded_n": len(cg_tr),
            "active_ret_pct": round(float(np.mean([r["ret"] for r in act])), 2) if act else None,
            "active_alpha_pct": round(float(np.mean([r["alpha"] for r in act])), 2) if act else None,
            "active_sharpe": round(float(np.mean([r["sharpe"] for r in act])), 3) if act else None,
            "active_sortino": round(float(np.mean([r["sortino"] for r in act])), 3) if act else None,
            "active_maxdd_pct": round(float(np.mean([r["dd"] for r in act])), 2) if act else None,
        })

        if mid != "aurora_r1":
            boot_out[mid] = {
                "name": m["name"],
                "rel_v3": _paired_bootstrap(au_rel, rel_arr, n_boot=n_boot, seed=seed),
                "uncapped_v2": _paired_bootstrap(au_unc, unc_arr, n_boot=n_boot, seed=seed),
                "no_cash_gate_rel_v3": _paired_bootstrap(au_ncg, ncg_arr, n_boot=n_boot, seed=seed),
            }
            # Active-only common-valid head-to-head
            common_idx = [i for i, p in enumerate(prompts) if p["models"]["aurora_r1"]["active"] and p["models"][mid]["active"]]
            ca = np.array([prompts[i]["models"]["aurora_r1"]["rel_v3"] for i in common_idx], dtype=float)
            cb = np.array([prompts[i]["models"][mid]["rel_v3"] for i in common_idx], dtype=float)
            active_h2h_out[mid] = {
                "name": m["name"],
                "common_active_n": len(common_idx),
                "aurora_mean_rel_v3": round(float(np.mean(ca)), 4) if len(ca) else None,
                "rival_mean_rel_v3": round(float(np.mean(cb)), 4) if len(cb) else None,
                "bootstrap": _paired_bootstrap(ca, cb, n_boot=n_boot, seed=seed) if len(ca) else None,
            }

    rows_out.sort(key=lambda r: r["rel_v3"], reverse=True)
    return {
        "n": n,
        "leaderboard": rows_out,
        "paired_bootstrap_vs_aurora": boot_out,
        "common_active_h2h_vs_aurora": active_h2h_out,
    }


def _print_table(title: str, res: Dict[str, Any]) -> None:
    print(f"\n=== {title} (n={res['n']}) ===")
    print(f"{'Model':24s} {'Act%':>6s} {'Strict%':>7s} {'rel_v3':>8s} {'unc_v2':>8s} {'noCG':>8s} {'CG(tr)':>7s} {'Ret%':>7s} {'Alpha%':>7s} {'MaxDD%':>7s}")
    for r in res["leaderboard"]:
        cg_s = f"{r['cash_gated_n']}({r['cash_gated_traded_n']})"
        print(
            f"{r['name']:24s} {r['microvm_active_pct']:6.1f} {r['strict_active_pct']:7.1f} "
            f"{r['rel_v3']:8.4f} {r['uncapped_v2']:8.4f} {r['no_cash_gate_rel_v3']:8.4f} {cg_s:>7s} "
            f"{r['active_ret_pct']:7.2f} {r['active_alpha_pct']:7.2f} {r['active_maxdd_pct']:7.2f}"
        )
    print(f"\nPaired Bootstrap vs Aurora-R1 (rel_v3, n={res['n']}):")
    for r in res["leaderboard"]:
        mid = r["id"]
        if mid == "aurora_r1":
            continue
        b = res["paired_bootstrap_vs_aurora"][mid]["rel_v3"]
        h = res["common_active_h2h_vs_aurora"][mid]
        hb = h["bootstrap"]
        print(
            f"  vs {r['name']:22s}: diff={b['diff']:+.4f} CI95=[{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}] "
            f"W-L-T={b['wins']}-{b['losses']}-{b['ties']} p={b['p']:.4f} | "
            f"active-only (n={h['common_active_n']}): diff={hb['diff']:+.4f} p={hb['p']:.4f}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce All-60 and Clean-44 Blind Test-C statistics offline.")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to blind_test_c_per_prompt_9models.json.")
    ap.add_argument("--n-boot", type=int, default=50_000, help="Number of paired bootstrap resamples.")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for bootstrap.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    prompts = data["prompts"]
    models = data["models"]
    clean_44 = [p for p in prompts if p.get("is_clean_44")]
    clean_42 = [p for p in prompts if p.get("task_type") == "authoring"]

    all60 = _summarize_subset(prompts, models, n_boot=args.n_boot, seed=args.seed)
    c44 = _summarize_subset(clean_44, models, n_boot=args.n_boot, seed=args.seed)
    c42 = _summarize_subset(clean_42, models, n_boot=args.n_boot, seed=args.seed)

    _print_table("BLIND TEST-C ALL-60", all60)
    _print_table("BLIND TEST-C CLEAN-44 (0 VERBATIM TEMPLATE OVERLAP)", c44)
    _print_table("BLIND TEST-C CLEAN-42 (0 NEAR-DUPLICATE JACCARD>=0.70)", c42)

    out = {"n_boot": args.n_boot, "seed": args.seed, "all_60": all60, "clean_44": c44, "clean_42": c42}
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
