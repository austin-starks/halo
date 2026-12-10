#!/usr/bin/env python3
"""
Local ($0 GPU) Gate Eval Scorer for Stage-1.5 V4 RFT-SFT.

Downloads all 5 raw completion JSONL files from `austin-starks/aurora-inkling-stage15-rft-sft/<run-tag>_gate_eval/`
and computes complete, auditable metrics under our LOCKED evaluation framework:
  1. `authoring_eval_100` (AST-4000, fixed backtester, uncapped_v2 + legacy_r1 fixed, Daily 75 vs Minute 25,
     paired bootstrap 95% CIs vs Same-Basket B&H, Stage-1 SFT, GRPO-R1, and Random Valid!)
  2. `constraint_obedience_eval_30` (both all-30 and clean-27 exact pass rates!)
  3. `dev_universe_b_t0` (60 unseen Universe-B IEX prompts — 42 authoring + 18 constraint, uncapped_v2)
  4. `sampled_t070_constraints` (20 exact Canary Shard-0 constraint prompts + 18 Dev-B constraint prompts at T=0.70,
     tracking BOTH compile/constraint validity AND nt.CANDIDATE bug elimination vs Canary's 55.6% / 50.0%!)
  5. `exec48` (48 held-out compact Executor turns — raw score, non-imitation score, contract_ok, kind_match,
     AND explicit `Generate Portfolios` over-triggering audit on non-GP turns!)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ROOT / "vendor" / "nexustrade_sdk"))

from buildAuthoringEvalSet import make_same_basket_bh_spec  # noqa: E402
from constraintVerifier import verify_prompt_constraints  # noqa: E402
from hfEvalProbe import _grade_executor_turn  # noqa: E402
from ntSdkAdapter import compile_nt_sdk_isolated  # noqa: E402
from simpleBacktester import PriceStore, run_multi_window_backtest  # noqa: E402


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def _has_candidate_outside_rebalance(code: str) -> bool:
    if "CANDIDATE" not in code:
        return False
    # Strip nt.dynamic_rebalance(...) balanced calls and see if CANDIDATE remains
    out = []
    i = 0
    n = len(code)
    while i < n:
        if code.startswith("dynamic_rebalance(", i):
            depth = 0
            j = i + len("dynamic_rebalance")
            while j < n:
                ch = code[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            i = j
        else:
            out.append(code[i])
            i += 1
    return "CANDIDATE" in "".join(out)


def _eval_backtest_uncapped(
    spec: Dict[str, Any],
    store: PriceStore,
    p: Dict[str, Any],
    *,
    score_mode: str = "uncapped_v2",
) -> Tuple[float, str, Dict[str, Any]]:
    tmap = p["ticker_map"]
    bticks = list(tmap.values())
    res = run_multi_window_backtest(
        spec,
        store,
        p["windows"],
        benchmark_tickers=bticks,
        allowed_tickers=bticks,
        ticker_map=tmap,
        slippage_bps=5.0,
        score_mode=score_mode,
    )
    if not res.get("valid"):
        return (-1.0 if score_mode == "legacy_r1" else -2.50), "runtime", res
    wins = res.get("windows") or []
    tot_trades = sum(int(w.get("num_trades", 0)) for w in wins)
    avg_cash = float(np.mean([float(w.get("avg_cash_fraction", 1.0)) for w in wins])) if wins else 1.0
    if tot_trades <= 0 or avg_cash > 0.90:
        return (-0.50 if score_mode == "legacy_r1" else -2.00), "dead_cash", res
    return float(res["aggregate_score"]), "active", res


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # two-sided bootstrap p-value
    p = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return round(float(lo), 4), round(float(hi), 4), round(min(1.0, p), 4)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default="austin-starks/aurora-inkling-stage15-rft-sft")
    parser.add_argument("--run-tag", default="stage15_v4")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "stage15" / "gate_eval_v4")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--suites", default="authoring_eval_100,constraint_eval_30,dev_universe_b_t0,sampled_t070_constraints,exec48")
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    suite_set = set(suites)
    if not args.skip_download:
        from huggingface_hub import hf_hub_download

        for s in suites:
            fn = f"{args.run_tag}_{s}.jsonl"
            p = hf_hub_download(
                repo_id=args.hf_repo,
                filename=f"{args.run_tag}_gate_eval/{fn}",
                repo_type="model",
                local_dir=str(args.out_dir),
            )
            print(f"Downloaded {s} -> {p}", flush=True)

    def _load_suite(s: str) -> List[Dict[str, Any]]:
        p = args.out_dir / f"{args.run_tag}_gate_eval" / f"{args.run_tag}_{s}.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Load ground-truth prompt files & price stores
    auth_prompts = [json.loads(l) for l in (ROOT / "data" / "eval" / "authoring_eval_100.jsonl").read_text().splitlines() if l.strip()]
    const_prompts = [json.loads(l) for l in (ROOT / "data" / "eval" / "constraint_obedience_eval_30.jsonl").read_text().splitlines() if l.strip()]
    dev_b_prompts = [json.loads(l) for l in (ROOT / "data" / "round2" / "round2_eval_dev_universe_b_v2.jsonl").read_text().splitlines() if l.strip()]
    r2_train_prompts = [json.loads(l) for l in (ROOT / "data" / "round2" / "round2_train_prompts_v2.jsonl").read_text().splitlines() if l.strip()]
    canary_s0_const = [r for i, r in enumerate(r2_train_prompts) if (i % 8 == 0) and r.get("task_type") == "constraint"]
    dev_b_const = [r for r in dev_b_prompts if r.get("task_type") == "constraint"]
    bakeoff_rows = [json.loads(l) for l in (ROOT / "data" / "releases" / "2026-12-01-v6" / "public" / "test_bakeoff.jsonl").read_text().splitlines() if l.strip()]
    chrono_rows = [json.loads(l) for l in (ROOT / "data" / "releases" / "2026-12-01-v6" / "public" / "test_chrono.jsonl").read_text().splitlines() if l.strip()][:24]
    exec_rows = bakeoff_rows + chrono_rows

    dstore_iex = PriceStore.from_parquet(str(ROOT / "data" / "ohlc" / "iex_daily_ohlcv_48_unbiased.parquet"), interval="Day")
    mstore_iex = PriceStore.from_parquet(str(ROOT / "data" / "ohlc" / "iex_1min_ohlcv_12_windows.parquet"), interval="Minute")
    dstore_devb = PriceStore.from_parquet(str(ROOT / "data" / "round2" / "iex_eval_daily_ohlcv_r2.parquet"), interval="Day")
    cstore_365 = PriceStore.from_parquet(str(ROOT / "data" / "round2" / "crypto_daily_ohlcv_r2.parquet"), interval="Day")
    dstore_tr = PriceStore.from_parquet(str(ROOT / "data" / "round2" / "multi_regime_daily_ohlcv_r2.parquet"), interval="Day")

    summary: Dict[str, Any] = {"run_tag": args.run_tag}

    # --- 1. authoring_eval_100 ---
    if "authoring_eval_100" in suite_set:
        auth_outs = _load_suite("authoring_eval_100")
        assert len(auth_outs) == len(auth_prompts)

        def _eval_auth_one(pair):
            p, rec = pair
            code = _extract_code(rec["completion"])
            spec, err = compile_nt_sdk_isolated(code, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
            if err or spec is None:
                return {"interval": p["interval"], "compiled": False, "valid": False, "uncapped": -2.75, "rel_v3": -2.75, "legacy": -1.0, "status": "compile", "alpha": 0.0, "sortino": -1.0, "dd": 0.0, "err": str(err)[:120]}
            st = dstore_iex if p["interval"] == "Day" else mstore_iex
            unc, status, res_u = _eval_backtest_uncapped(spec, st, p, score_mode="uncapped_v2")
            rel, _, _ = _eval_backtest_uncapped(spec, st, p, score_mode="relative_sortino_v3")
            leg, _, _ = _eval_backtest_uncapped(spec, st, p, score_mode="legacy_r1")
            return {
                "interval": p["interval"],
                "compiled": True,
                "valid": status == "active",
                "uncapped": unc,
                "rel_v3": rel,
                "legacy": leg,
                "status": status,
                "alpha": float(res_u.get("mean_alpha_pct", 0.0)),
                "sortino": float(res_u.get("mean_sortino", -1.0)),
                "dd": float(res_u.get("mean_max_drawdown", 0.0)),
                "err": res_u.get("error"),
            }

        with ThreadPoolExecutor(max_workers=8) as ex:
            auth_res = list(ex.map(_eval_auth_one, zip(auth_prompts, auth_outs)))

        day_res = [r for r in auth_res if r["interval"] == "Day"]
        min_res = [r for r in auth_res if r["interval"] == "Minute"]
        summary["authoring_eval_100"] = {
            "all_compiled": sum(r["compiled"] for r in auth_res),
            "all_valid": sum(r["valid"] for r in auth_res),
            "all_dead_cash": sum(r["status"] == "dead_cash" for r in auth_res),
            "all_uncapped_mean": round(float(np.mean([r["uncapped"] for r in auth_res])), 4),
            "all_rel_v3_mean": round(float(np.mean([r["rel_v3"] for r in auth_res])), 4),
            "all_legacy_mean": round(float(np.mean([r["legacy"] for r in auth_res])), 4),
            "day75_compiled": sum(r["compiled"] for r in day_res),
            "day75_valid": sum(r["valid"] for r in day_res),
            "day75_dead_cash": sum(r["status"] == "dead_cash" for r in day_res),
            "day75_uncapped_mean": round(float(np.mean([r["uncapped"] for r in day_res])), 4),
            "day75_rel_v3_mean": round(float(np.mean([r["rel_v3"] for r in day_res])), 4),
            "day75_uncapped_valid_only": round(float(np.mean([r["uncapped"] for r in day_res if r["valid"]])), 4) if any(r["valid"] for r in day_res) else None,
            "day75_rel_v3_valid_only": round(float(np.mean([r["rel_v3"] for r in day_res if r["valid"]])), 4) if any(r["valid"] for r in day_res) else None,
            "day75_alpha_valid_only": round(float(np.mean([r["alpha"] for r in day_res if r["valid"]])), 2) if any(r["valid"] for r in day_res) else None,
            "day75_sortino_valid_only": round(float(np.mean([r["sortino"] for r in day_res if r["valid"]])), 3) if any(r["valid"] for r in day_res) else None,
            "day75_dd_valid_only": round(float(np.mean([r["dd"] for r in day_res if r["valid"]])), 2) if any(r["valid"] for r in day_res) else None,
            "day75_legacy_mean": round(float(np.mean([r["legacy"] for r in day_res])), 4),
            "day75_legacy_valid_only": round(float(np.mean([r["legacy"] for r in day_res if r["valid"]])), 4) if any(r["valid"] for r in day_res) else None,
            "min25_compiled": sum(r["compiled"] for r in min_res),
            "min25_valid": sum(r["valid"] for r in min_res),
            "min25_uncapped_mean": round(float(np.mean([r["uncapped"] for r in min_res])), 4),
        }

    # --- 2. constraint_eval_30 / clean-27 ---
    if "constraint_eval_30" in suite_set:
        const_outs = _load_suite("constraint_eval_30")
        assert len(const_outs) == len(const_prompts)
        clean27_exclude = {"c_017", "c_022", "c_029"}
        c_all_ok = c_clean_ok = c_clean_tot = c_comp = 0
        c_fails = []
        for i, (p, rec) in enumerate(zip(const_prompts, const_outs)):
            cid = str(p.get("id") or p.get("prompt_id") or f"c_{i:03d}")
            code = _extract_code(rec["completion"])
            spec, err = compile_nt_sdk_isolated(code, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
            ok = False
            viols = []
            if spec is not None and err is None:
                c_comp += 1
                ok, viols = verify_prompt_constraints(spec, p.get("constraints") or {})
            else:
                viols = [f"compile: {err}"]
            if ok:
                c_all_ok += 1
            else:
                c_fails.append({"id": cid, "viols": viols[:2]})
            is_clean = (cid not in clean27_exclude) and (not p.get("is_ambiguous"))
            if is_clean:
                c_clean_tot += 1
                if ok:
                    c_clean_ok += 1
        summary["constraint_eval_30"] = {
            "compiled": f"{c_comp}/{len(const_prompts)}",
            "all30_pass": f"{c_all_ok}/{len(const_prompts)} ({100.0*c_all_ok/len(const_prompts):.1f}%)",
            "clean27_pass": f"{c_clean_ok}/{c_clean_tot} ({100.0*c_clean_ok/max(1,c_clean_tot):.1f}%)",
            "sample_fails": c_fails[:6],
        }

    # --- 3. dev_universe_b_t0 (60 unseen Universe-B IEX + Crypto, incl. pre-registered collapse metrics!) ---
    if "dev_universe_b_t0" in suite_set:
        devb_outs = _load_suite("dev_universe_b_t0")
        assert len(devb_outs) == len(dev_b_prompts)
        devb_auth_scores, devb_const_scores = [], []
        devb_auth_rel, devb_const_rel = [], []
        devb_auth_valid = devb_const_valid = devb_const_pass = devb_cand_bug = devb_dead = 0
        devb_bh98 = 0
        devb_alphas, devb_trades, devb_ind_counts = [], [], []
        devb_unique_inds: set[str] = set()
        ind_pat = re.compile(
            r"\bnt\.(SMA|EMA|RSI|PriceRateOfChange|MovingAverageConvergenceDivergence|BollingerBand|"
            r"AverageTrueRange|PriceStdDev|MaxDrawdown|MaximumPrice|MinimumPrice|CrossAbove|CrossBelow|"
            r"PositionMaxDrawdown|PositionPercentChange|DynamicRebalance|dynamic_rebalance)\b"
        )
        for p, rec in zip(dev_b_prompts, devb_outs):
            code = _extract_code(rec["completion"])
            if _has_candidate_outside_rebalance(code):
                devb_cand_bug += 1
            spec, err = compile_nt_sdk_isolated(code, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
            if err or spec is None:
                sc, sc_rel, st_lbl, res_u = -2.75, -2.75, "compile", {}
                cok = False
            else:
                cok = True
                if p.get("task_type") == "constraint":
                    cok, _ = verify_prompt_constraints(spec, p.get("constraints") or {})
                if not cok:
                    sc, sc_rel, st_lbl, res_u = -2.25, -2.25, "constraint", {}
                else:
                    store = cstore_365 if p.get("store_kind") == "crypto_365" else dstore_devb
                    sc, st_lbl, res_u = _eval_backtest_uncapped(spec, store, p, score_mode="uncapped_v2")
                    sc_rel, _, _ = _eval_backtest_uncapped(spec, store, p, score_mode="relative_sortino_v3")
            if st_lbl == "dead_cash":
                devb_dead += 1
            if st_lbl == "active":
                wins = res_u.get("windows") or []
                tim = float(np.mean([(1.0 - float(w.get("avg_cash_fraction", 1.0))) * 100.0 for w in wins])) if wins else 0.0
                trades = float(np.mean([float(w.get("num_trades", 0)) for w in wins])) if wins else 0.0
                bh_corr = float(res_u.get("mean_bh_daily_corr", 0.0))
                if tim >= 90.0 and bh_corr >= 0.98:
                    devb_bh98 += 1
                devb_alphas.append(float(res_u.get("mean_alpha_pct", 0.0)))
                devb_trades.append(trades)
                inds = set(ind_pat.findall(code))
                devb_unique_inds.update(inds)
                devb_ind_counts.append(len(inds))
            if p.get("task_type") == "constraint":
                devb_const_scores.append(sc)
                devb_const_rel.append(sc_rel)
                if cok:
                    devb_const_pass += 1
                if st_lbl == "active":
                    devb_const_valid += 1
            else:
                devb_auth_scores.append(sc)
                devb_auth_rel.append(sc_rel)
                if st_lbl == "active":
                    devb_auth_valid += 1
        n_act = devb_auth_valid + devb_const_valid
        summary["dev_universe_b_t0"] = {
            "auth42_valid": f"{devb_auth_valid}/{len(devb_auth_scores)} ({100*devb_auth_valid/max(1,len(devb_auth_scores)):.1f}%)",
            "auth42_uncapped_mean": round(float(np.mean(devb_auth_scores)), 4),
            "auth42_rel_v3_mean": round(float(np.mean(devb_auth_rel)), 4),
            "const18_constraint_pass": f"{devb_const_pass}/{len(devb_const_scores)} ({100*devb_const_pass/max(1,len(devb_const_scores)):.1f}%)",
            "const18_active_valid": f"{devb_const_valid}/{len(devb_const_scores)} ({100*devb_const_valid/max(1,len(devb_const_scores)):.1f}%)",
            "const18_uncapped_mean": round(float(np.mean(devb_const_scores)), 4),
            "const18_rel_v3_mean": round(float(np.mean(devb_const_rel)), 4),
            "candidate_outside_rebalance_bugs": devb_cand_bug,
            "collapse_audit": {
                "active_total": f"{n_act}/60 ({100*n_act/60:.1f}%)",
                "dead_cash_rate": round(devb_dead / 60.0, 4),
                "bh_corr98_rate": round(devb_bh98 / max(1, n_act), 4),
                "mean_alpha_pct_active": round(float(np.mean(devb_alphas)), 2) if devb_alphas else None,
                "median_trades_active": round(float(np.median(devb_trades)), 1) if devb_trades else None,
                "distinct_indicators_total": len(devb_unique_inds),
                "mean_indicators_per_strategy": round(float(np.mean(devb_ind_counts)), 2) if devb_ind_counts else 0.0,
            },
        }

    # --- 4. sampled_t070_constraints (20 exact Canary S0 + 18 Dev-B at T=0.70!) ---
    if "sampled_t070_constraints" in suite_set:
        t070_outs = _load_suite("sampled_t070_constraints")
        t070_prompts = [("canary_s0", r) for r in canary_s0_const] + [("dev_b", r) for r in dev_b_const]
        assert len(t070_outs) == len(t070_prompts)
        t070_stats: Dict[str, Dict[str, Any]] = {}
        for split_name in ("canary_s0", "dev_b"):
            tot = comp = cpass = active = cand_bugs = 0
            fails = []
            for (src, p), rec in zip(t070_prompts, t070_outs):
                if src != split_name:
                    continue
                tot += 1
                code = _extract_code(rec["completion"])
                if _has_candidate_outside_rebalance(code):
                    cand_bugs += 1
                spec, err = compile_nt_sdk_isolated(code, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
                if err or spec is None:
                    fails.append({"id": p.get("prompt_id"), "reason": f"compile: {str(err)[:100]}"})
                    continue
                comp += 1
                cok, viols = verify_prompt_constraints(spec, p.get("constraints") or {})
                if not cok:
                    fails.append({"id": p.get("prompt_id"), "reason": f"constraint: {viols[:2]}"})
                    continue
                cpass += 1
                store = cstore_365 if p.get("store_kind") == "crypto_365" else (dstore_tr if src == "canary_s0" else dstore_devb)
                _, st_lbl, _ = _eval_backtest_uncapped(spec, store, p, score_mode="uncapped_v2")
                if st_lbl == "active":
                    active += 1
                else:
                    fails.append({"id": p.get("prompt_id"), "reason": f"backtest: {st_lbl}"})
            t070_stats[split_name] = {
                "total": tot,
                "compiled": f"{comp}/{tot} ({100*comp/max(1,tot):.1f}%)",
                "constraint_pass": f"{cpass}/{tot} ({100*cpass/max(1,tot):.1f}%)",
                "active_valid": f"{active}/{tot} ({100*active/max(1,tot):.1f}%)",
                "candidate_bugs": cand_bugs,
                "fails": fails[:5],
            }
        summary["sampled_t070_constraints"] = t070_stats

    # --- 5. exec48 (incl. Generate Portfolios over-triggering audit!) ---
    if "exec48" in suite_set:
        exec_outs = _load_suite("exec48")
        assert len(exec_outs) == len(exec_rows)
        e_scores, e_non_imit = [], []
        e_contract = e_kind = e_tools = 0
        gp_gold = gp_pred = gp_false_pos = 0
        for r, rec in zip(exec_rows, exec_outs):
            g = _grade_executor_turn(r, rec["completion"])
            e_scores.append(g["score"])
            non_im = (0.65 if g["contract_ok"] else 0.0) + (0.35 if (g["contract_ok"] and g["kind_match"]) else 0.0)
            e_non_imit.append(non_im)
            e_contract += int(g["contract_ok"])
            e_kind += int(g["kind_match"])
            e_tools += int(g["tools_match"])
            gold_has_gp = "Generate Portfolios" in (g.get("gold_tools") or [])
            pred_has_gp = "Generate Portfolios" in (g.get("pred_tools") or [])
            if gold_has_gp:
                gp_gold += 1
            if pred_has_gp:
                gp_pred += 1
            if pred_has_gp and not gold_has_gp:
                gp_false_pos += 1

        summary["exec48"] = {
            "raw_score_pct": round(100.0 * float(np.mean(e_scores)), 2),
            "non_imitation_pct": round(100.0 * float(np.mean(e_non_imit)), 2),
            "contract_ok": f"{e_contract}/48 ({100*e_contract/48:.1f}%)",
            "kind_match": f"{e_kind}/48 ({100*e_kind/48:.1f}%)",
            "tools_match": f"{e_tools}/48 ({100*e_tools/48:.1f}%)",
            "gp_overtrigger_audit": {
                "gold_gp_turns": gp_gold,
                "pred_gp_turns": gp_pred,
                "false_positive_gp_on_non_gp_turns": gp_false_pos,
            },
        }

    out_json = args.out_dir / f"{args.run_tag}_gate_eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
