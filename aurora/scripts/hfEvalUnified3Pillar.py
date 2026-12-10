#!/usr/bin/env python3
"""
Unified 3-Pillar Held-Out Benchmark on HF Jobs (1x H200, free HF credits).

Evaluates Base Inkling-2-Mini, Stage-1 SFT (checkpoint-700), and Stage-2 Offline GRPO
(exact composed r=32 LoRA, with optional Stage-2 delta scaling e.g. 0.5 / 0.75 / 1.0)
under IDENTICAL settings (fixed spec, max_new_tokens=768, max_input_tokens=11264,
Thinking effort level: 0) across all 3 unseen benchmarks:
  1. 100 unseen 2024-2026 trading prompts (5/10/20 bps, Daily vs Minute, compiled-only vs all,
     dead-cash rate, paired bootstrap 95% CIs vs Same-Basket B&H, Random, and Stage-1 SFT)
  2. 30 unseen 2024-2026 explicit user-constraint obedience prompts (constraintVerifier.py)
  3. 48 held-out Aurora Executor turns (preamble-tolerant contract-first soft-overlap scorer)

Checkpoints results incrementally to private HF after each evaluated model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def _scale_stage2_in_composed_lora(composed_dir: Path, out_dir: Path, stage2_scale: float) -> Path:
    """Scales the second half (Stage-2 GRPO delta) of an exact composed r=32 LoRA by `stage2_scale`."""
    if abs(stage2_scale - 1.0) < 1e-6:
        return composed_dir
    from safetensors.torch import load_file, save_file

    cfg = json.loads((composed_dir / "adapter_config.json").read_text())
    r_total = int(cfg["r"])
    assert r_total % 2 == 0, f"Expected even composed rank, got {r_total}"
    r_half = r_total // 2
    weights = load_file(str(composed_dir / "adapter_model.safetensors"))
    scaled: Dict[str, torch.Tensor] = {}
    for k, t in weights.items():
        if ".lora_B." in k:
            # [out_features, r_total] -> scale columns [r_half:] by stage2_scale
            t_new = t.clone()
            t_new[:, r_half:] = (t_new[:, r_half:].float() * stage2_scale).to(t.dtype)
            scaled[k] = t_new.contiguous()
        else:
            scaled[k] = t.contiguous()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(scaled, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return out_dir


def _bootstrap_ci_95(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--eval-dir", type=Path, default=Path("/mnt/eval_repo/eval_bundle"))
    parser.add_argument("--sft-adapter-dir", type=Path, default=Path("/mnt/sft_repo/checkpoint-700"))
    parser.add_argument("--grpo-adapter-dir", type=Path, default=Path("/mnt/grpo_repo/round1_494_clean"))
    parser.add_argument("--upload-repo", default="austin-starks/aurora-inkling-stage2-grpo")
    parser.add_argument("--out-tag", default="unified_3pillar_r1_494")
    parser.add_argument("--models", default="base_inkling,sft_checkpoint_700,grpo_r1_scale100,grpo_r1_scale050")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--exec-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/unified_eval"))
    args = parser.parse_args()

    t_global = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Put vendored MIT SDK & scripts on sys.path
    sys.path.insert(0, str(args.eval_dir / "vendor" / "nexustrade_sdk"))
    sys.path.insert(0, str(args.eval_dir / "scripts"))
    sys.path.insert(0, str(args.eval_dir.parent / "stage2" / "scripts"))

    from buildAuthoringEvalSet import make_same_basket_bh_spec
    from constraintVerifier import verify_prompt_constraints
    from hfEvalProbe import _grade_executor_turn, generate_batch
    from ntSdkAdapter import compile_nt_sdk_isolated
    from simpleBacktester import PriceStore, run_multi_window_backtest

    dstore = PriceStore.from_parquet(str(args.eval_dir / "ohlc" / "iex_daily_ohlcv_48_unbiased.parquet"), interval="Day")
    mstore = PriceStore.from_parquet(str(args.eval_dir / "ohlc" / "iex_1min_ohlcv_12_windows.parquet"), interval="Minute")

    auth_prompts = [json.loads(l) for l in (args.eval_dir / "authoring_eval_100.jsonl").read_text().splitlines() if l.strip()]
    const_prompts = [json.loads(l) for l in (args.eval_dir / "constraint_obedience_eval_30.jsonl").read_text().splitlines() if l.strip()]
    bakeoff_rows = [json.loads(l) for l in (args.eval_dir / "test_bakeoff.jsonl").read_text().splitlines() if l.strip()]
    chrono_rows = [json.loads(l) for l in (args.eval_dir / "test_chrono.jsonl").read_text().splitlines() if l.strip()][:24]
    exec_rows = bakeoff_rows + chrono_rows
    print(f"[1/4] Loaded {len(auth_prompts)} trading + {len(const_prompts)} constraint + {len(exec_rows)} executor prompts", flush=True)

    # Compute exact Same-Basket B&H vectors
    bh_scores = np.array([
        run_multi_window_backtest(
            make_same_basket_bh_spec(len(p["basket"])),
            dstore if p["interval"] == "Day" else mstore,
            p["windows"],
            ticker_map=p["ticker_map"],
            slippage_bps=5.0,
        )["aggregate_score"]
        for p in auth_prompts
    ], dtype=np.float64)

    auth_convs = [[{"role": "user", "content": p["prompt"]}] for p in auth_prompts]
    const_convs = [[{"role": "user", "content": p["prompt"]}] for p in const_prompts]
    exec_convs = [r["messages"][:-1] for r in exec_rows]

    print(f"[2/4] Loading {args.base_model} on CUDA...", flush=True)
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
    from huggingface_hub import HfApi
    from peft import PeftModel

    cfg = resolve_build_config(args.base_model, revision=None, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(args.base_model, trust_remote_code=True, revision=None)
    tokenizer = resolve_tokenizer(proc)
    base_model = auto_load_model(
        args.base_model,
        trust_remote_code=True,
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    base_model.eval()
    print(f"Base model ready in {time.perf_counter() - t_global:.1f}s", flush=True)

    model_specs: List[Tuple[str, Optional[Path]]] = []
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    for name in wanted:
        if name == "base_inkling":
            model_specs.append((name, None))
        elif name == "sft_checkpoint_700":
            model_specs.append((name, args.sft_adapter_dir))
        elif name == "grpo_r1_scale100":
            model_specs.append((name, args.grpo_adapter_dir))
        elif name == "grpo_r1_scale075":
            p = _scale_stage2_in_composed_lora(args.grpo_adapter_dir, args.work_dir / "grpo_scale075", 0.75)
            model_specs.append((name, p))
        elif name == "grpo_r1_scale050":
            p = _scale_stage2_in_composed_lora(args.grpo_adapter_dir, args.work_dir / "grpo_scale050", 0.50)
            model_specs.append((name, p))
        else:
            raise ValueError(f"Unknown model spec: {name}")

    results: Dict[str, Any] = {
        "base_model": args.base_model,
        "max_new_tokens": args.max_new_tokens,
        "n_authoring": len(auth_prompts),
        "n_constraints": len(const_prompts),
        "n_executor": len(exec_rows),
        "same_basket_bh_mean_5bps": round(float(np.mean(bh_scores)), 4),
        "models": {},
    }
    raw_score_vecs: Dict[str, np.ndarray] = {}
    completions_dump: List[Dict[str, Any]] = []
    api = HfApi()

    for label, adapter_path in model_specs:
        t0 = time.perf_counter()
        print(f"\n[3/4] Evaluating {label} (adapter={adapter_path})...", flush=True)
        if adapter_path is not None:
            active_model = PeftModel.from_pretrained(base_model, str(adapter_path))
            active_model.eval()
        else:
            active_model = base_model

        # Generate all 3 pillars (greedy decoding, Thinking effort level: 0)
        auth_outs = generate_batch(active_model, tokenizer, auth_convs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=2560, reasoning_effort="none")
        const_outs = generate_batch(active_model, tokenizer, const_convs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=2560, reasoning_effort="none")
        exec_outs = generate_batch(active_model, tokenizer, exec_convs, batch_size=args.exec_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=11264, reasoning_effort="none")

        # Detach LoRA cleanly so base_model stays pristine for the next adapter!
        if adapter_path is not None:
            base_model = active_model.unload()
            del active_model
            torch.cuda.empty_cache()

        # Pillar 1: Score 100 unseen trading prompts (parallel compile once -> backtest 5/10/20 bps)
        with ThreadPoolExecutor(max_workers=8) as pool:
            auth_compiled = list(pool.map(compile_nt_sdk_isolated, auth_outs))
            const_compiled = list(pool.map(compile_nt_sdk_isolated, const_outs))

        scores_by_bps: Dict[int, List[float]] = {5: [], 10: [], 20: []}
        day_all, day_val, min_all, min_val = [], [], [], []
        day_dead, min_dead = 0, 0
        comp_cnt, val_cnt = 0, 0
        val_scores_5: List[float] = []
        err_hist: Dict[str, int] = {}

        for p, out, (spec, cerr) in zip(auth_prompts, auth_outs, auth_compiled):
            store = dstore if p["interval"] == "Day" else mstore
            if spec is not None and cerr is None:
                comp_cnt += 1
                mw5 = run_multi_window_backtest(spec, store, p["windows"], ticker_map=p["ticker_map"], slippage_bps=5.0)
                mw5["compiled"] = True
            else:
                mw5 = {"compiled": False, "valid": False, "error": cerr, "aggregate_score": -1.0, "windows": []}
            s5_val = float(mw5["aggregate_score"])
            scores_by_bps[5].append(s5_val)
            is_dead = False
            if mw5["valid"]:
                val_cnt += 1
                val_scores_5.append(s5_val)
                wins = mw5.get("windows") or []
                is_dead = all(abs(float(w.get("score", 0.0)) + 0.50) < 1e-4 for w in wins) if wins else (abs(s5_val + 0.50) < 1e-4)
            else:
                ek = str(mw5.get("error") or "unknown")[:60]
                err_hist[ek] = err_hist.get(ek, 0) + 1

            if p["interval"] == "Day":
                day_all.append(s5_val)
                if mw5["valid"]:
                    day_val.append(s5_val)
                if is_dead:
                    day_dead += 1
            else:
                min_all.append(s5_val)
                if mw5["valid"]:
                    min_val.append(s5_val)
                if is_dead:
                    min_dead += 1

            for bps in (10, 20):
                if spec is not None and cerr is None:
                    mwb = run_multi_window_backtest(spec, store, p["windows"], ticker_map=p["ticker_map"], slippage_bps=float(bps))
                    scores_by_bps[bps].append(float(mwb["aggregate_score"]))
                else:
                    scores_by_bps[bps].append(-1.0)

            completions_dump.append({
                "model": label, "task": "authoring", "prompt_id": p["prompt_id"],
                "interval": p["interval"], "compiled": bool(mw5.get("compiled")),
                "valid": bool(mw5.get("valid")), "is_dead_cash": is_dead,
                "score_5bps": s5_val, "error": mw5.get("error"), "completion": out,
            })

        s5_arr = np.asarray(scores_by_bps[5], dtype=np.float64)
        raw_score_vecs[label] = s5_arr
        margin_bh = s5_arr - bh_scores

        # Pillar 2: Score 30 unseen explicit-constraint obedience prompts
        c_comp, c_obey, c_valid_obey = 0, 0, 0
        c_scores_all, c_scores_compliant = [], []
        c_viols: Dict[str, int] = {}
        for p, out, (spec, cerr) in zip(const_prompts, const_outs, const_compiled):
            store = dstore if p["interval"] == "Day" else mstore
            if spec is None or cerr is not None:
                c_scores_all.append(-1.0)
                completions_dump.append({"model": label, "task": "constraint", "prompt_id": p["prompt_id"], "compiled": False, "obeys": False, "score_5bps": -1.0, "completion": out})
                continue
            c_comp += 1
            ok, viols = verify_prompt_constraints(spec, p["constraints"])
            if not ok:
                for v in viols:
                    c_viols[v] = c_viols.get(v, 0) + 1
                c_scores_all.append(-0.75)
                completions_dump.append({"model": label, "task": "constraint", "prompt_id": p["prompt_id"], "compiled": True, "obeys": False, "violations": viols, "score_5bps": -0.75, "completion": out})
                continue
            c_obey += 1
            mw = run_multi_window_backtest(spec, store, p["windows"], ticker_map=p["ticker_map"], slippage_bps=5.0)
            sc = float(mw["aggregate_score"]) if mw["valid"] else -0.85
            c_scores_all.append(sc)
            if mw["valid"]:
                c_valid_obey += 1
                c_scores_compliant.append(sc)
            completions_dump.append({"model": label, "task": "constraint", "prompt_id": p["prompt_id"], "compiled": True, "obeys": True, "valid": bool(mw["valid"]), "score_5bps": sc, "completion": out})

        # Pillar 3: Score 48 held-out Aurora Executor turns
        exec_grades = [_grade_executor_turn(r, o) for r, o in zip(exec_rows, exec_outs)]
        for r, o, g in zip(exec_rows, exec_outs, exec_grades):
            completions_dump.append({"model": label, "task": "executor", "rowId": r.get("rowId"), "grade": g, "completion": o[:1200]})

        model_res: Dict[str, Any] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "pillar1_trading_100": {
                "compile_rate": round(comp_cnt / len(auth_prompts), 4),
                "valid_rate": round(val_cnt / len(auth_prompts), 4),
                "mean_score_5bps": round(float(np.mean(s5_arr)), 4),
                "valid_only_mean_5bps": round(float(np.mean(val_scores_5)), 4) if val_scores_5 else None,
                "day_all_5bps": round(float(np.mean(day_all)), 4),
                "day_valid_only_5bps": round(float(np.mean(day_val)), 4) if day_val else None,
                "day_valid_rate": round(len(day_val) / len(day_all), 4),
                "day_dead_cash_count": day_dead,
                "minute_all_5bps": round(float(np.mean(min_all)), 4),
                "minute_valid_only_5bps": round(float(np.mean(min_val)), 4) if min_val else None,
                "minute_valid_rate": round(len(min_val) / len(min_all), 4),
                "minute_dead_cash_count": min_dead,
                "margin_vs_bh_5bps": round(float(np.mean(margin_bh)), 4),
                "margin_vs_bh_ci95": _bootstrap_ci_95(margin_bh),
                "mean_score_10bps": round(float(np.mean(scores_by_bps[10])), 4),
                "mean_score_20bps": round(float(np.mean(scores_by_bps[20])), 4),
                "top_errors": dict(sorted(err_hist.items(), key=lambda kv: kv[1], reverse=True)[:6]),
            },
            "pillar2_constraints_30": {
                "compile_rate": round(c_comp / len(const_prompts), 4),
                "constraint_obedience_rate": round(c_obey / len(const_prompts), 4),
                "obedience_given_compiled": round(c_obey / max(1, c_comp), 4),
                "compliant_and_valid_rate": round(c_valid_obey / len(const_prompts), 4),
                "mean_score_5bps": round(float(np.mean(c_scores_all)), 4),
                "compliant_only_mean_5bps": round(float(np.mean(c_scores_compliant)), 4) if c_scores_compliant else None,
                "top_violations": dict(sorted(c_viols.items(), key=lambda kv: kv[1], reverse=True)[:6]),
            },
            "pillar3_executor_48": {
                "mean_score": round(float(np.mean([g["score"] for g in exec_grades])), 4),
                "contract_ok_rate": round(float(np.mean([g["contract_ok"] for g in exec_grades])), 4),
                "schema_valid_rate": round(float(np.mean([g["schema_valid"] for g in exec_grades])), 4),
                "allowlist_ok_rate": round(float(np.mean([g["allowlist_ok"] for g in exec_grades])), 4),
                "no_hallucinated_ids_rate": round(float(np.mean([g["no_hallucinated_ids"] for g in exec_grades])), 4),
                "kind_match_rate": round(float(np.mean([g["kind_match"] for g in exec_grades])), 4),
                "tool_overlap_mean": round(float(np.mean([g["tool_overlap"] for g in exec_grades])), 4),
                "any_tool_overlap_rate": round(float(np.mean([g["any_tool_overlap"] for g in exec_grades])), 4),
            },
        }
        if "sft_checkpoint_700" in raw_score_vecs and label != "sft_checkpoint_700":
            diff_sft = s5_arr - raw_score_vecs["sft_checkpoint_700"]
            model_res["pillar1_trading_100"]["margin_vs_sft_5bps"] = round(float(np.mean(diff_sft)), 4)
            model_res["pillar1_trading_100"]["margin_vs_sft_ci95"] = _bootstrap_ci_95(diff_sft)

        results["models"][label] = model_res
        print(json.dumps({label: model_res}, indent=2), flush=True)

        # Incremental checkpoint upload after each model
        out_json = args.work_dir / f"{args.out_tag}_results.json"
        out_jsonl = args.work_dir / f"{args.out_tag}_completions.jsonl"
        out_json.write_text(json.dumps(results, indent=2) + "\n")
        with out_jsonl.open("w") as f:
            for row in completions_dump:
                f.write(json.dumps(row) + "\n")
        api.upload_file(path_or_fileobj=str(out_json), path_in_repo=f"eval_3pillar/{args.out_tag}_results.json", repo_id=args.upload_repo, repo_type="model")
        print(f"  [checkpointed] uploaded eval_3pillar/{args.out_tag}_results.json after {label}", flush=True)

    api.upload_file(path_or_fileobj=str(out_jsonl), path_in_repo=f"eval_3pillar/{args.out_tag}_completions.jsonl", repo_id=args.upload_repo, repo_type="model")
    print(f"\n[4/4] ALL DONE in {time.perf_counter() - t_global:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
