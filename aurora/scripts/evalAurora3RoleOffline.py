#!/usr/bin/env python3
"""
White Circle Halo Competition — Single-Command Offline 3-Role Evaluation (`finetune.eval_command`).

Runs 100% OFFLINE with ZERO API keys on either:
  - Base model (`--model thinkingmachines/Inkling-2-Mini`), OR
  - Our unified 3-role post-trained adapter (`--adapter <hf_repo> --adapter-subfolder <subdir>`).

Evaluates ALL 3 live NexusTrade Aurora roles + unseen Universe-C in one reproducible run:
  1. Role 1 — Planner V1 (`planner_chrono_39`, 39 held-out requests):
       Strict 6-key raw JSON, zero Executor leaks, 100-tool catalog validity, terminal step.
  2. Role 2 — Executor V6 (`exec48`, 48 held-out multi-turn Compact ReAct-v3 turns):
       Contract validity, kind match, tool match, non-imitation score.
  3. Role 3 — Strategy Author & Constraints (`constraint_eval_30`, `authoring_eval_100`,
       and unseen `test_universe_c` 60 PIT-2024 IEX multi-asset prompts):
       AST-4000 compile rate, constraint obedience, deterministic OHLCV multi-window backtest
       (`relative_sortino_v3`, `uncapped_v2`, `legacy_r1`), alpha vs B&H, and B&H collapse audit.

Supports `--score-only --preds-dir <dir>` for instant deterministic CPU verification ($0 GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
AURORA_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(AURORA_DIR / "vendor" / "nexustrade_sdk"))

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEFAULT_EVAL_REPO = "austin-starks/nexustrade-aurora-executor-v1"
DEFAULT_SUITES = "planner_chrono_39,exec48,constraint_eval_30,authoring_eval_100,test_universe_c"


def _set_seed(seed: int) -> None:
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_file(root: Path, *candidates: str) -> Path:
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {candidates} found under {root}")


def _ensure_eval_dir(eval_dir: Optional[Path], eval_repo: str) -> Path:
    if eval_dir is not None and eval_dir.exists():
        return eval_dir
    from huggingface_hub import snapshot_download

    target = eval_dir if eval_dir is not None else Path("/tmp/aurora_eval_data")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=eval_repo,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=[
            "eval_bundle/authoring_eval_100.jsonl",
            "eval_bundle/constraint_obedience_eval_30.jsonl",
            "eval_bundle/test_bakeoff.jsonl",
            "eval_bundle/test_chrono.jsonl",
            "eval_bundle/ohlc/*.parquet",
            "round2_v2/prompts/round2_eval_test_universe_c_pit2024_v2.jsonl",
            "round2_v2/data/iex_eval_daily_ohlcv_r2.parquet",
            "stage16/planner_v1_eval_chrono.jsonl",
            "stage16/planner_allowed_steps.json",
        ],
    )
    return target


def _load_allowed_steps_any(data_dir: Path) -> set:
    from scoreStage16PlannerV1 import _load_live_allowed_steps

    minimal = data_dir / "stage16" / "planner_allowed_steps.json"
    if minimal.exists():
        return set(json.loads(minimal.read_text(encoding="utf-8"))["allowed_steps"])
    return _load_live_allowed_steps(_resolve_file(data_dir, "stage16/aurora_planner_v1_assets.json"))


def _generate_all_suites(
    *,
    model_id: str,
    model_rev: str,
    adapter_repo: Optional[str],
    adapter_subfolder: Optional[str],
    eval_dir: Path,
    out_dir: Path,
    suites: List[str],
    seed: int,
    batch_size: int,
    exec_batch_size: int,
    planner_batch_size: int,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
        from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer

        cfg = resolve_build_config(model_id, revision=model_rev, trust_remote_code=True)
        apply_family_patches(cfg, None)
        proc = load_processing_class(model_id, trust_remote_code=True, revision=model_rev)
        tok = resolve_tokenizer(proc)
        model = auto_load_model(
            model_id,
            revision=model_rev,
            config=cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else "auto",
        )
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=model_rev,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if adapter_repo and adapter_repo.lower() != "none":
        kw: Dict[str, Any] = {}
        if adapter_subfolder:
            kw["subfolder"] = adapter_subfolder
        model = PeftModel.from_pretrained(model, adapter_repo, **kw)
        model = model.merge_and_unload()
    model.eval()

    def _run_batch(messages_list: List[List[Dict[str, Any]]], bs: int, max_new: int, max_in: int) -> List[str]:
        outs: List[str] = []
        i = 0
        cur_bs = bs
        while i < len(messages_list):
            chunk = messages_list[i : i + cur_bs]
            texts = [
                tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
                for m in chunk
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_in).to(model.device)
            in_len = enc["input_ids"].shape[1]
            try:
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                for row_toks in gen[:, in_len:]:
                    outs.append(tok.decode(row_toks, skip_special_tokens=True).strip())
                i += len(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
        return outs

    def _load(rel: str) -> List[Dict[str, Any]]:
        p = eval_dir / rel
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _save(suite: str, rows: List[Dict[str, Any]]) -> None:
        (out_dir / f"{suite}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    if "planner_chrono_39" in suites:
        rows = _load("stage16/planner_v1_eval_chrono.jsonl")
        outs = _run_batch([r["messages"][:-1] for r in rows], planner_batch_size, 1024, 10240)
        _save("planner_chrono_39", [{"rowId": r["rowId"], "suite": "planner_chrono_39", "completion": c} for r, c in zip(rows, outs)])

    if "exec48" in suites:
        rows = _load("eval_bundle/test_bakeoff.jsonl") + _load("eval_bundle/test_chrono.jsonl")[:24]
        outs = _run_batch([r["messages"][:-1] for r in rows], exec_batch_size, 1536, 11264)
        _save("exec48", [{"rowId": r["rowId"], "suite": "exec48", "completion": c} for r, c in zip(rows, outs)])

    if "constraint_eval_30" in suites:
        rows = _load("eval_bundle/constraint_obedience_eval_30.jsonl")
        outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], batch_size, 2048, 4096)
        _save("constraint_eval_30", [{"id": r.get("id") or r.get("prompt_id"), "suite": "constraint_eval_30", "completion": c} for r, c in zip(rows, outs)])

    if "authoring_eval_100" in suites:
        rows = _load("eval_bundle/authoring_eval_100.jsonl")
        outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], batch_size, 2048, 4096)
        _save("authoring_eval_100", [{"id": r.get("id") or r.get("prompt_id"), "suite": "authoring_eval_100", "completion": c} for r, c in zip(rows, outs)])

    if "test_universe_c" in suites:
        rows = [json.loads(l) for l in _resolve_file(
            eval_dir,
            "round2_v2/prompts/round2_eval_test_universe_c_pit2024_v2.jsonl",
            "round2/round2_eval_test_universe_c_pit2024_v2.jsonl",
            "round2_v2/round2_eval_test_universe_c_pit2024_v2.jsonl",
        ).read_text(encoding="utf-8").splitlines() if l.strip()]
        outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], batch_size, 2048, 4096)
        _save("test_universe_c", [{"id": r.get("prompt_id"), "prompt_id": r.get("prompt_id"), "suite": "test_universe_c", "completion": c} for r, c in zip(rows, outs)])


def _generate_all_suites_sglang(
    *,
    sglang_url: str,
    served_model: str,
    eval_dir: Path,
    out_dir: Path,
    suites: List[str],
    seed: int,
    workers: int,
) -> None:
    import concurrent.futures
    import time
    import urllib.request

    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = sglang_url.rstrip("/")

    def _call(messages: List[Dict[str, Any]], max_new: int, req_seed: int) -> str:
        payload = {
            "model": served_model,
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": int(max_new),
            "seed": int(req_seed),
            "reasoning_effort": "none",
            "chat_template_kwargs": {"reasoning_effort": "none"},
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=240) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                return str(msg.get("content") or "").strip()
            except Exception:
                if attempt == 2:
                    return ""
                time.sleep(2.0)
        return ""

    def _strip_asst(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = [dict(m) for m in msgs]
        while out and out[-1].get("role") == "assistant":
            out.pop()
        return out

    def _load(rel: str) -> List[Dict[str, Any]]:
        p = eval_dir / rel
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _save(suite: str, rows: List[Dict[str, Any]]) -> None:
        (out_dir / f"{suite}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        def _run_batch(convs: List[List[Dict[str, Any]]], max_new: int) -> List[str]:
            futs = [ex.submit(_call, c, max_new, seed + i) for i, c in enumerate(convs)]
            return [f.result() for f in futs]

        if "planner_chrono_39" in suites:
            rows = _load("stage16/planner_v1_eval_chrono.jsonl")
            outs = _run_batch([_strip_asst(r["messages"]) for r in rows], 1024)
            _save("planner_chrono_39", [{"rowId": r["rowId"], "suite": "planner_chrono_39", "completion": c} for r, c in zip(rows, outs)])

        if "exec48" in suites:
            rows = _load("eval_bundle/test_bakeoff.jsonl") + _load("eval_bundle/test_chrono.jsonl")[:24]
            outs = _run_batch([_strip_asst(r["messages"]) for r in rows], 1536)
            _save("exec48", [{"rowId": r["rowId"], "suite": "exec48", "completion": c} for r, c in zip(rows, outs)])

        if "constraint_eval_30" in suites:
            rows = _load("eval_bundle/constraint_obedience_eval_30.jsonl")
            outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], 2048)
            _save("constraint_eval_30", [{"id": r.get("id") or r.get("prompt_id"), "suite": "constraint_eval_30", "completion": c} for r, c in zip(rows, outs)])

        if "authoring_eval_100" in suites:
            rows = _load("eval_bundle/authoring_eval_100.jsonl")
            outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], 2048)
            _save("authoring_eval_100", [{"id": r.get("id") or r.get("prompt_id"), "suite": "authoring_eval_100", "completion": c} for r, c in zip(rows, outs)])

        if "test_universe_c" in suites:
            rows = [json.loads(l) for l in _resolve_file(
                eval_dir,
                "round2_v2/prompts/round2_eval_test_universe_c_pit2024_v2.jsonl",
                "round2/round2_eval_test_universe_c_pit2024_v2.jsonl",
                "round2_v2/round2_eval_test_universe_c_pit2024_v2.jsonl",
            ).read_text(encoding="utf-8").splitlines() if l.strip()]
            outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], 2048)
            _save("test_universe_c", [{"id": r.get("prompt_id"), "prompt_id": r.get("prompt_id"), "suite": "test_universe_c", "completion": c} for r, c in zip(rows, outs)])


def _score_offline(preds_dir: Path, data_dir: Path, suites: List[str], prefix: str = "") -> Dict[str, Any]:
    import numpy as np
    from constraintVerifier import verify_prompt_constraints
    from hfEvalProbe import _grade_executor_turn
    from ntSdkAdapter import compile_nt_sdk_isolated
    from scoreStage16PlannerV1 import _load_live_allowed_steps, _score_one_deterministic
    from simpleBacktester import PriceStore, run_multi_window_backtest

    def _pred_path(suite: str) -> Path:
        for cand in [preds_dir / f"{prefix}{suite}.jsonl", preds_dir / f"{suite}.jsonl"]:
            if cand.exists():
                return cand
        raise FileNotFoundError(f"Missing predictions for {suite} in {preds_dir}")

    def _extract_code(text: str) -> str:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
        return m.group(1).strip() if m else text.strip()

    def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    results: Dict[str, Any] = {"suites": {}}
    role_scores: Dict[str, float] = {}

    if "planner_chrono_39" in suites:
        allowed = _load_allowed_steps_any(data_dir)
        preds = _load_jsonl(_pred_path("planner_chrono_39"))
        det_rows = [_score_one_deterministic(r["completion"], allowed) for r in preds]
        hard_pct = 100.0 * sum(1 for d in det_rows if d["all_hard_pass"]) / max(1, len(det_rows))
        cat_pct = 100.0 * sum(1 for d in det_rows if d["catalog_valid"]) / max(1, len(det_rows))
        results["suites"]["planner_chrono_39"] = {
            "n": len(det_rows),
            "all_hard_pass_pct": round(hard_pct, 2),
            "catalog_valid_pct": round(cat_pct, 2),
        }
        role_scores["role1_planner"] = hard_pct

    if "exec48" in suites:
        g_b = _load_jsonl(_resolve_file(data_dir, "releases/2026-12-01-v6/public/test_bakeoff.jsonl", "eval_bundle/test_bakeoff.jsonl", "test_bakeoff.jsonl"))
        g_c = _load_jsonl(_resolve_file(data_dir, "releases/2026-12-01-v6/public/test_chrono.jsonl", "eval_bundle/test_chrono.jsonl", "test_chrono.jsonl"))[:24]
        gold = g_b + g_c
        preds = _load_jsonl(_pred_path("exec48"))
        raw_s, non_im_s = [], []
        for gr, pr in zip(gold, preds):
            g = _grade_executor_turn(gr, pr["completion"])
            raw_s.append(g["score"])
            non_im_s.append((0.65 if g["contract_ok"] else 0.0) + (0.35 if (g["contract_ok"] and g["kind_match"]) else 0.0))
        non_im_pct = 100.0 * float(np.mean(non_im_s))
        results["suites"]["exec48"] = {
            "n": len(preds),
            "non_imitation_pct": round(non_im_pct, 2),
            "raw_score_pct": round(100.0 * float(np.mean(raw_s)), 2),
        }
        role_scores["role2_executor"] = non_im_pct

    r3_parts: List[float] = []
    if "constraint_eval_30" in suites:
        c_prompts = _load_jsonl(_resolve_file(data_dir, "eval/constraint_obedience_eval_30.jsonl", "eval_bundle/constraint_obedience_eval_30.jsonl"))
        preds = _load_jsonl(_pred_path("constraint_eval_30"))
        ok_cnt = 0
        for p, rec in zip(c_prompts, preds):
            spec, err = compile_nt_sdk_isolated(_extract_code(rec["completion"]), max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
            if spec is not None and err is None:
                ok, _ = verify_prompt_constraints(spec, p.get("constraints") or {})
                ok_cnt += int(ok)
        cpct = 100.0 * ok_cnt / max(1, len(c_prompts))
        results["suites"]["constraint_eval_30"] = {"n": len(c_prompts), "pass_pct": round(cpct, 2)}
        r3_parts.append(cpct)

    if "authoring_eval_100" in suites:
        a_prompts = _load_jsonl(_resolve_file(data_dir, "eval/authoring_eval_100.jsonl", "eval_bundle/authoring_eval_100.jsonl"))
        preds = _load_jsonl(_pred_path("authoring_eval_100"))
        dstore = PriceStore.from_parquet(str(_resolve_file(data_dir, "ohlc/iex_daily_ohlcv_48_unbiased.parquet", "eval_bundle/ohlc/iex_daily_ohlcv_48_unbiased.parquet")), interval="Day")
        mstore = PriceStore.from_parquet(str(_resolve_file(data_dir, "ohlc/iex_1min_ohlcv_12_windows.parquet", "eval_bundle/ohlc/iex_1min_ohlcv_12_windows.parquet")), interval="Minute")
        valid_cnt = 0
        day_rel, day_unc = [], []
        for p, rec in zip(a_prompts, preds):
            spec, err = compile_nt_sdk_isolated(_extract_code(rec["completion"]), max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
            if err or spec is None:
                if p["interval"] == "Day":
                    day_rel.append(-2.75)
                    day_unc.append(-2.75)
                continue
            st = dstore if p["interval"] == "Day" else mstore
            tmap = p["ticker_map"]
            bticks = list(tmap.values())
            res_u = run_multi_window_backtest(spec, st, p["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="uncapped_v2")
            res_r = run_multi_window_backtest(spec, st, p["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="relative_sortino_v3")
            wins = res_u.get("windows") or []
            tot_tr = sum(int(w.get("num_trades", 0)) for w in wins)
            avg_c = float(np.mean([float(w.get("avg_cash_fraction", 1.0)) for w in wins])) if wins else 1.0
            active = bool(res_u.get("valid")) and tot_tr > 0 and avg_c <= 0.95
            if active:
                valid_cnt += 1
            if p["interval"] == "Day":
                day_unc.append(float(res_u["aggregate_score"]) if active else (-2.00 if res_u.get("valid") else -2.50))
                day_rel.append(float(res_r["aggregate_score"]) if active else (-2.00 if res_r.get("valid") else -2.50))
        vpct = 100.0 * valid_cnt / max(1, len(a_prompts))
        results["suites"]["authoring_eval_100"] = {
            "n": len(a_prompts),
            "active_valid_pct": round(vpct, 2),
            "day75_uncapped_mean": round(float(np.mean(day_unc)), 4),
            "day75_rel_v3_mean": round(float(np.mean(day_rel)), 4),
        }
        r3_parts.append(vpct)

    if "test_universe_c" in suites:
        uc_prompts = _load_jsonl(_resolve_file(
            data_dir,
            "round2_v2/prompts/round2_eval_test_universe_c_pit2024_v2.jsonl",
            "round2/round2_eval_test_universe_c_pit2024_v2.jsonl",
            "round2_v2/round2_eval_test_universe_c_pit2024_v2.jsonl",
        ))
        preds = _load_jsonl(_pred_path("test_universe_c"))
        eq_p = _resolve_file(data_dir, "round2_v2/data/iex_eval_daily_ohlcv_r2.parquet", "round2/iex_eval_daily_ohlcv_r2.parquet", "round2_v2/iex_eval_daily_ohlcv_r2.parquet")
        eq_st = PriceStore.from_parquet(str(eq_p), interval="Day")
        cr_st = eq_st
        for _cand in ("round2_v2/data/crypto_daily_ohlcv_r2.parquet", "round2/crypto_daily_ohlcv_r2.parquet", "round2_v2/crypto_daily_ohlcv_r2.parquet"):
            if (data_dir / _cand).exists():
                cr_st = PriceStore.from_parquet(str(data_dir / _cand), interval="Day")
                break
        uc_valid = uc_bh98 = 0
        uc_rel, uc_unc, uc_alphas = [], [], []
        for p, rec in zip(uc_prompts, preds):
            spec, err = compile_nt_sdk_isolated(_extract_code(rec["completion"]), max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
            if err or spec is None:
                uc_rel.append(-2.75)
                uc_unc.append(-2.75)
                continue
            if p.get("task_type") == "constraint":
                cok, _ = verify_prompt_constraints(spec, p.get("constraints") or {})
                if not cok:
                    uc_rel.append(-2.25)
                    uc_unc.append(-2.25)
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
                uc_valid += 1
                uc_alphas.append(float(res_u.get("mean_alpha_pct", 0.0)))
                if (1.0 - avg_c) * 100.0 >= 90.0 and float(res_u.get("mean_bh_daily_corr", 0.0)) >= 0.98:
                    uc_bh98 += 1
            uc_unc.append(float(res_u["aggregate_score"]) if active else (-2.00 if res_u.get("valid") else -2.50))
            uc_rel.append(float(res_r["aggregate_score"]) if active else (-2.00 if res_r.get("valid") else -2.50))
        uc_vpct = 100.0 * uc_valid / max(1, len(uc_prompts))
        results["suites"]["test_universe_c"] = {
            "n": len(uc_prompts),
            "active_valid_pct": round(uc_vpct, 2),
            "rel_v3_mean": round(float(np.mean(uc_rel)), 4),
            "uncapped_mean": round(float(np.mean(uc_unc)), 4),
            "mean_alpha_pct_active": round(float(np.mean(uc_alphas)), 2) if uc_alphas else None,
            "bh_corr98_rate": round(uc_bh98 / max(1, uc_valid), 4),
        }
        r3_parts.append(uc_vpct)

    if r3_parts:
        role_scores["role3_strategy_author"] = float(np.mean(r3_parts))

    results["role_scores_pct"] = {k: round(v, 2) for k, v in role_scores.items()}
    results["aurora_3role_composite_pct"] = round(float(np.mean(list(role_scores.values()))), 2) if role_scores else 0.0
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--model-rev", default=DEFAULT_REV)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter-subfolder", default=None)
    ap.add_argument("--eval-repo", default=DEFAULT_EVAL_REPO)
    ap.add_argument("--eval-dir", type=Path, default=None)
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--pred-prefix", default="")
    ap.add_argument("--suites", default=DEFAULT_SUITES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--exec-batch-size", type=int, default=4)
    ap.add_argument("--planner-batch-size", type=int, default=8)
    ap.add_argument("--backend", choices=["auto", "transformers", "sglang"], default="auto")
    ap.add_argument("--sglang-url", default=None)
    ap.add_argument("--served-model", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    eval_dir = _ensure_eval_dir(args.eval_dir, args.eval_repo)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    if not args.score_only:
        use_sglang = args.backend == "sglang" or (args.backend == "auto" and bool(args.sglang_url))
        if use_sglang:
            if not args.sglang_url:
                raise SystemExit("--backend sglang requires --sglang-url (e.g. http://127.0.0.1:8000/v1)")
            _generate_all_suites_sglang(
                sglang_url=args.sglang_url,
                served_model=args.served_model or args.model,
                eval_dir=eval_dir,
                out_dir=args.preds_dir,
                suites=suites,
                seed=args.seed,
                workers=args.workers,
            )
        else:
            _generate_all_suites(
                model_id=args.model,
                model_rev=args.model_rev,
                adapter_repo=args.adapter,
                adapter_subfolder=args.adapter_subfolder,
                eval_dir=eval_dir,
                out_dir=args.preds_dir,
                suites=suites,
                seed=args.seed,
                batch_size=args.batch_size,
                exec_batch_size=args.exec_batch_size,
                planner_batch_size=args.planner_batch_size,
            )

    res = _score_offline(args.preds_dir, eval_dir, suites, prefix=args.pred_prefix)
    res["model"] = args.model
    res["adapter"] = args.adapter
    res["seed"] = args.seed
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
