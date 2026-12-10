#!/usr/bin/env python3
"""
White Circle Halo Competition — Best Use of Baseten (Part A: Baseten Model APIs).

Evaluates four frontier open-weights models hosted on Baseten Model APIs
(`baseten model-api predict`, zero manual API key required after `baseten auth login --web`)
apples-to-apples against `Aurora-R1` across:
  1. One-Shot Blind Test-C (`60` unseen tickers, 2024-07-01..2026-11-24)
  2. Role-2 Agent Executor `exec48` (`48` held-out compact ReAct-v3 turns)
  3. Hard Constraints `const30` (`30` structural constraint prompts)

Records per-request wall latency, prompt/completion/reasoning tokens, estimated
Baseten Model APIs credit spend, and both strict AST-4000 and fair-mode (`def` helper)
scores using the exact same scorer as `evalAurora3RoleOffline.py`.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import subprocess
import sys
import threading
import time
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
AURORA_DIR = SCRIPTS_DIR.parent
ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "halo-competition")))
SCRATCH = Path(os.environ.get("AURORA_SCRATCH_DIR", str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(AURORA_DIR / "vendor" / "nexustrade_sdk"))
sys.path.insert(0, str(SCRATCH))

from constraintVerifier import verify_prompt_constraints
from hfEvalProbe import _grade_executor_turn
from ntSdkAdapter import compile_nt_sdk_isolated
from simpleBacktester import PriceStore, run_multi_window_backtest

# Verified live on `baseten model-api list` (excluding non-contributor Muse Spark)
MODELS: List[Tuple[str, Dict[str, Any]]] = [
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017", {"pin": 0.30, "pout": 1.20, "max_tokens_code": 8192, "max_tokens_exec": 4096}),
    ("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", {"pin": 0.60, "pout": 2.40, "max_tokens_code": 4096, "max_tokens_exec": 2048}),
    ("zai-org/GLM-5.4", {"pin": 1.40, "pout": 4.40, "max_tokens_code": 8192, "max_tokens_exec": 4096}),
    ("moonshotai/Kimi-K3.1-Pro", {"pin": 2.00, "pout": 10.00, "max_tokens_code": 16384, "max_tokens_exec": 4096}),
]

OUT_DIR = ROOT / "data/stage16/baseten_eval"
CACHE_PATH = OUT_DIR / "baseten_model_apis_cache.jsonl"
SUMMARY_PATH = OUT_DIR / "baseten_model_apis_summary.json"
HARD_CAP_FREE_CREDITS_USD = 35.00


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def _strip_asst(msgs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    out = [dict(m) for m in msgs]
    while out and out[-1].get("role") == "assistant":
        out.pop()
    return out


def _call_baseten_cli(
    model: str,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    retries: int = 5,
    timeout_s: int = 240,
) -> Tuple[str, Dict[str, Any], float, Optional[str]]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Optional[str] = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["baseten", "model-api", "predict", "--model", model, "--file", "-"],
                input=body_bytes,
                capture_output=True,
                timeout=timeout_s,
            )
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                last_err = (proc.stderr.decode("utf-8", errors="ignore") or proc.stdout.decode("utf-8", errors="ignore"))[:300]
                wait_s = min(6.0 * (2 ** attempt), 45.0) if "429" in last_err else min(2.0 * (attempt + 1), 10.0)
                time.sleep(wait_s)
                continue
            obj = json.loads(proc.stdout.decode("utf-8", errors="ignore"))
            if "error" in obj and not obj.get("choices"):
                last_err = str(obj["error"])[:300]
                time.sleep(min(2.0 * (attempt + 1), 8.0))
                continue
            msg = (obj.get("choices") or [{}])[0].get("message") or {}
            content = str(msg.get("content") or "").strip()
            usage = obj.get("usage") or {}
            if not content:
                last_err = f"empty_content(finish={(obj.get('choices') or [{}])[0].get('finish_reason')}, rc_len={len(str(msg.get('reasoning_content') or ''))})"
                time.sleep(1.0)
                continue
            return content, usage, dt, None
        except subprocess.TimeoutExpired:
            last_err = f"timeout_{timeout_s}s"
            time.sleep(2.0)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:240]}"
            time.sleep(2.0)
    return "", {}, 0.0, last_err


def _est_cost(usage: Dict[str, Any], pin: float, pout: float) -> float:
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    return (pt * pin + ct * pout) / 1e6


def _run_suite(
    suite_name: str,
    items: List[Tuple[str, List[Dict[str, str]]]],
    *,
    is_exec: bool,
    spend_state: Dict[str, Any],
    spend_lock: threading.Lock,
    workers: int = 6,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cached: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for rec in _load_jsonl(CACHE_PATH):
        if rec.get("ok") and rec.get("completion"):
            cached[(rec["model"], rec["suite"], rec["prompt_id"])] = rec

    write_lock = threading.Lock()
    out: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m, _ in MODELS}

    for model, cfg in MODELS:
        max_toks = cfg["max_tokens_exec"] if is_exec else cfg["max_tokens_code"]
        todo: List[Tuple[str, List[Dict[str, str]]]] = []
        for rid, msgs in items:
            key = (model, suite_name, rid)
            if key in cached:
                out[model][rid] = cached[key]
            else:
                todo.append((rid, msgs))
        print(f"[{suite_name}] {model}: cached={len(out[model])}/{len(items)}, todo={len(todo)}", flush=True)
        if not todo:
            continue

        def _work(pair: Tuple[str, List[Dict[str, str]]]) -> None:
            rid, msgs = pair
            with spend_lock:
                if spend_state["total"] >= HARD_CAP_FREE_CREDITS_USD:
                    return
            content, usage, dt, err = _call_baseten_cli(model, msgs, max_tokens=max_toks)
            cost = _est_cost(usage, cfg["pin"], cfg["pout"])
            ok = (err is None) and bool(content)
            with spend_lock:
                spend_state["total"] += cost
                k = f"{model}:{suite_name}"
                spend_state["by_key"][k] = spend_state["by_key"].get(k, 0.0) + cost
            rec = {
                "provider": "baseten_model_apis",
                "model": model,
                "suite": suite_name,
                "prompt_id": rid,
                "ok": ok,
                "err": err,
                "latency_s": round(dt, 3),
                "est_credit_usd": round(cost, 6),
                "usage": usage,
                "completion": content,
            }
            with write_lock:
                with CACHE_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if ok:
                    out[model][rid] = rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_work, todo))

        k = f"{model}:{suite_name}"
        lats = [float(r.get("latency_s") or 0.0) for r in out[model].values() if r.get("latency_s")]
        med_lat = float(np.median(lats)) if lats else 0.0
        print(
            f"[{suite_name}] {model}: ok={len(out[model])}/{len(items)} | "
            f"med_lat={med_lat:.2f}s | suite_credit=${spend_state['by_key'].get(k, 0.0):.3f} | "
            f"total_credit=${spend_state['total']:.3f}",
            flush=True,
        )
    return out


def _score_test_c(model_recs: Dict[str, Dict[str, Any]], test_rows: List[Dict[str, Any]], eq_st: PriceStore, cr_st: PriceStore) -> Dict[str, Any]:
    strict_valid = strict_compiled = bh98 = 0
    rel_all, unc_all = [], []
    act_alpha, act_sharpe, act_sortino, act_mdd, act_ret, act_upi = [], [], [], [], [], []
    err_counts: Dict[str, int] = {}

    for p in test_rows:
        pid = p["prompt_id"]
        rec = model_recs.get(pid)
        comp = str(rec.get("completion") or "") if rec else ""
        if not comp:
            err_counts["missing_completion"] = err_counts.get("missing_completion", 0) + 1
            rel_all.append(-2.75)
            unc_all.append(-2.75)
            continue
        spec, err = compile_nt_sdk_isolated(_extract_code(comp), max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
        if err or spec is None:
            ek = str(err or "compile_none").split("\n")[0][:90]
            err_counts[ek] = err_counts.get(ek, 0) + 1
            rel_all.append(-2.75)
            unc_all.append(-2.75)
            continue
        strict_compiled += 1
        if p.get("task_type") == "constraint":
            cok, _ = verify_prompt_constraints(spec, p.get("constraints") or {})
            if not cok:
                err_counts["constraint_fail"] = err_counts.get("constraint_fail", 0) + 1
                rel_all.append(-2.25)
                unc_all.append(-2.25)
                continue
        st = cr_st if p.get("store_kind") == "crypto_365" else eq_st
        tmap = p["ticker_map"]
        bticks = list(tmap.values())
        res_u = run_multi_window_backtest(spec, st, p["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="uncapped_v2")
        res_r = run_multi_window_backtest(spec, st, p["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="relative_sortino_v3")
        wins = res_u.get("windows") or []
        tot_tr = sum(int(w.get("num_trades", 0)) for w in wins)
        avg_c = float(np.mean([float(w.get("avg_cash_fraction", 1.0)) for w in wins])) if wins else 1.0
        active = bool(res_u.get("valid")) and tot_tr > 0 and avg_c <= 0.95
        if active:
            strict_valid += 1
            act_alpha.append(float(res_u.get("mean_alpha_pct", 0.0)))
            act_sharpe.append(float(np.mean([float(w.get("sharpe_ratio", 0.0)) for w in wins])))
            act_sortino.append(float(np.mean([float(w.get("sortino_ratio", 0.0)) for w in wins])))
            act_mdd.append(float(np.mean([abs(float(w.get("max_drawdown", 0.0))) for w in wins])))
            act_ret.append(float(np.mean([float(w.get("percent_change", 0.0)) for w in wins])))
            act_upi.append(float(np.mean([float(w.get("ulcer_performance_index", 0.0)) for w in wins])))
            if (1.0 - avg_c) * 100.0 >= 90.0 and float(res_u.get("mean_bh_daily_corr", 0.0)) >= 0.98:
                bh98 += 1
        else:
            err_counts["dead_cash_or_invalid_bt"] = err_counts.get("dead_cash_or_invalid_bt", 0) + 1
        unc_all.append(float(res_u["aggregate_score"]) if active else (-2.00 if res_u.get("valid") else -2.50))
        rel_all.append(float(res_r["aggregate_score"]) if active else (-2.00 if res_r.get("valid") else -2.50))

    n = max(1, len(test_rows))
    return {
        "n": len(test_rows),
        "strict_compiled": strict_compiled,
        "strict_active_valid": strict_valid,
        "strict_active_valid_pct": round(100.0 * strict_valid / n, 2),
        "strict_rel_v3_all60": round(float(np.mean(rel_all)), 4),
        "strict_uncapped_all60": round(float(np.mean(unc_all)), 4),
        "active_mean_return_pct": round(float(np.mean(act_ret)), 2) if act_ret else None,
        "active_mean_alpha_pct": round(float(np.mean(act_alpha)), 2) if act_alpha else None,
        "active_median_alpha_pct": round(float(np.median(act_alpha)), 2) if act_alpha else None,
        "active_mean_sharpe": round(float(np.mean(act_sharpe)), 3) if act_sharpe else None,
        "active_mean_sortino": round(float(np.mean(act_sortino)), 3) if act_sortino else None,
        "active_mean_maxdd_pct": round(float(np.mean(act_mdd)), 2) if act_mdd else None,
        "active_mean_upi": round(float(np.mean(act_upi)), 3) if act_upi else None,
        "bh_corr98_count": bh98,
        "top_errors": dict(sorted(err_counts.items(), key=lambda kv: -kv[1])[:8]),
    }


def main() -> int:
    spend_lock = threading.Lock()
    spend_state: Dict[str, Any] = {"total": 0.0, "by_key": {}}

    test_rows = _load_jsonl(ROOT / "data/round2/round2_eval_test_universe_c_pit2024_v2.jsonl")
    exec_gold = (
        _load_jsonl(ROOT / "data/releases/2026-12-01-v6/public/test_bakeoff.jsonl")
        + _load_jsonl(ROOT / "data/releases/2026-12-01-v6/public/test_chrono.jsonl")[:24]
    )
    const_rows = _load_jsonl(ROOT / "data/eval/constraint_obedience_eval_30.jsonl")

    tc_items = [(r["prompt_id"], [{"role": "user", "content": r["prompt"]}]) for r in test_rows]
    e48_items = [(r["rowId"], _strip_asst(r["messages"])) for r in exec_gold]
    c30_items = [(r.get("id") or r.get("prompt_id"), [{"role": "user", "content": r["prompt"]}]) for r in const_rows]

    tc_out = _run_suite("test_universe_c", tc_items, is_exec=False, spend_state=spend_state, spend_lock=spend_lock, workers=2)
    e48_out = _run_suite("exec48", e48_items, is_exec=True, spend_state=spend_state, spend_lock=spend_lock, workers=2)
    c30_out = _run_suite("const30", c30_items, is_exec=False, spend_state=spend_state, spend_lock=spend_lock, workers=2)

    eq_st = PriceStore.from_parquet(str(ROOT / "data/round2/iex_eval_daily_ohlcv_r2.parquet"), interval="Day")
    cr_st = PriceStore.from_parquet(str(ROOT / "data/round2/crypto_daily_ohlcv_r2.parquet"), interval="Day")

    summary: Dict[str, Any] = {
        "provider": "baseten_model_apis",
        "est_total_free_credit_usd": round(spend_state["total"], 4),
        "est_credit_by_key": {k: round(v, 4) for k, v in spend_state["by_key"].items()},
        "models": {},
    }

    for model, cfg in MODELS:
        tc_s = _score_test_c(tc_out[model], test_rows, eq_st, cr_st)

        # exec48
        raw_s, non_im_s = [], []
        for gr in exec_gold:
            rec = e48_out[model].get(gr["rowId"])
            comp = str(rec.get("completion") or "") if rec else ""
            g = _grade_executor_turn(gr, comp)
            raw_s.append(g["score"])
            non_im_s.append((0.65 if g["contract_ok"] else 0.0) + (0.35 if (g["contract_ok"] and g["kind_match"]) else 0.0))

        # const30 (strict AST-4000 AND fair-mode allowing `def` helpers)
        import nexustrade as nt
        c_ok = 0
        c_fair_ok = 0
        for p in const_rows:
            rid = p.get("id") or p.get("prompt_id")
            rec = c30_out[model].get(rid)
            comp = str(rec.get("completion") or "") if rec else ""
            if comp:
                code = _extract_code(comp)
                spec, err = compile_nt_sdk_isolated(code, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
                if spec is not None and err is None:
                    ok, _ = verify_prompt_constraints(spec, p.get("constraints") or {})
                    c_ok += int(ok)
                    c_fair_ok += int(ok)
                else:
                    safe_b = {
                        "range": range, "len": len, "min": min, "max": max, "abs": abs, "sum": sum,
                        "float": float, "int": int, "str": str, "bool": bool, "list": list, "dict": dict,
                        "tuple": tuple, "set": set, "enumerate": enumerate, "zip": zip, "round": round,
                        "sorted": sorted, "True": True, "False": False, "None": None,
                        "__import__": lambda name, *a, **k: nt if name == "nexustrade" else (_ for _ in ()).throw(ImportError(name)),
                    }
                    ns = {"__builtins__": safe_b, "nt": nt, "nexustrade": nt}
                    try:
                        exec(compile(code, "<fair_const30>", "exec"), ns, ns)
                        bk = ns.get("book")
                        fspec = bk.to_dict() if hasattr(bk, "to_dict") else (bk if isinstance(bk, dict) else None)
                        if fspec is not None:
                            ok, _ = verify_prompt_constraints(fspec, p.get("constraints") or {})
                            c_fair_ok += int(ok)
                    except Exception:
                        pass

        all_recs = list(tc_out[model].values()) + list(e48_out[model].values()) + list(c30_out[model].values())
        lats = [float(r["latency_s"]) for r in all_recs if r.get("latency_s")]
        out_toks = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in all_recs]
        in_toks = [int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in all_recs]
        tok_s = [int((r.get("usage") or {}).get("completion_tokens") or 0) / float(r["latency_s"]) for r in all_recs if r.get("latency_s") and float(r["latency_s"]) > 0]

        summary["models"][model] = {
            "pricing_per_1m": {"in": cfg["pin"], "out": cfg["pout"]},
            "completed_requests": len(all_recs),
            "median_latency_s": round(float(np.median(lats)), 2) if lats else None,
            "p95_latency_s": round(float(np.percentile(lats, 95)), 2) if lats else None,
            "median_output_tok_per_s": round(float(np.median(tok_s)), 1) if tok_s else None,
            "total_prompt_tokens": int(sum(in_toks)),
            "total_completion_tokens": int(sum(out_toks)),
            "test_universe_c_strict": tc_s,
            "exec48": {
                "n": len(exec_gold),
                "raw_score_pct": round(100.0 * float(np.mean(raw_s)), 2),
                "non_imitation_pct": round(100.0 * float(np.mean(non_im_s)), 2),
            },
            "const30_strict": {
                "n": len(const_rows),
                "pass_count": c_ok,
                "pass_pct": round(100.0 * c_ok / max(1, len(const_rows)), 2),
            },
            "const30_fair": {
                "n": len(const_rows),
                "pass_count": c_fair_ok,
                "pass_pct": round(100.0 * c_fair_ok / max(1, len(const_rows)), 2),
            },
        }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== BASETEN MODEL APIS SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
