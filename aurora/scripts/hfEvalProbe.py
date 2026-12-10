#!/usr/bin/env python3
"""
Single-load H200 Evaluation Probe on Hugging Face Jobs (free HF credits, $0 Modal spend):
Compares Base `thinkingmachines/Inkling-2-Mini` vs. Stage-1 SFT (`checkpoint-700`) in ONE
model load (via PeftModel.disable_adapter()) on:
  1. Official 100-prompt NexusTrade Python SDK Authoring Eval (`authoring_eval_100.jsonl`)
     - Scored via zero-exec AST interpreter (`ntSdkAdapter.py`) + `simpleBacktester.py`
     - Reports compile rate, Day/Minute OOS scores, Sortino, MaxDD, margin vs. Same-Basket
       Buy-and-Hold with 95% bootstrap CI, and 5/10/20 bps slippage sensitivity.
  2. Pillar-1 Production Executor Accuracy (`test_bakeoff.jsonl` 24 + `test_chrono.jsonl` sample)
     - Reports schemaValid, live oneOf(...) allowlist compliance, zero hallucinated ObjectIds,
       move-kind match (`actions` vs `finalAnswer`), and gold tool-set match.

Uploads full JSON results and every generated completion back to the private HF repo.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _extract_object_ids(text: str) -> set[str]:
    return set(re.findall(r"\b[0-9a-f]{24}\b", text))


def _extract_allowed_tools_from_messages(row: Dict[str, Any]) -> Optional[set[str]]:
    if isinstance(row.get("allowlist"), list) and row["allowlist"]:
        return {str(t).strip() for t in row["allowlist"] if str(t).strip()}
    # Search all prefix messages in reverse for the live turn's `oneOf(...)` (skipping literal `oneOf(...)` in docs)
    for m in reversed(row.get("messages", [])):
        txt = str(m.get("content", ""))
        matches = re.findall(r"oneOf\(([^)]+)\)", txt)
        for raw in reversed(matches):
            if raw.strip() == "..." or "..." in raw:
                continue
            tools = [t.strip().strip('"').strip("'").strip("`") for t in raw.split(",") if t.strip()]
            if tools:
                return set(tools)
    return None


def _extract_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    """Preamble-tolerant JSON object extractor matching NexusTrade Aurora's live parser."""
    s = raw.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", s, flags=re.S | re.I)
    cand = fence.group(1).strip() if fence else s
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Scan for a balanced JSON dict after an optional user-facing preamble line
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", cand):
        try:
            obj, _ = dec.raw_decode(cand, m.start())
            if isinstance(obj, dict) and ("actions" in obj or "finalAnswer" in obj or "thought" in obj):
                return obj
        except Exception:
            continue
    return None


def _grade_executor_turn(row: Dict[str, Any], completion: str) -> Dict[str, Any]:
    raw = completion.strip()
    obj = _extract_json_dict(raw)
    if obj is None:
        return {
            "schema_valid": False,
            "allowlist_ok": False,
            "no_hallucinated_ids": False,
            "contract_ok": False,
            "kind_match": False,
            "tools_match": False,
            "tool_overlap": 0.0,
            "any_tool_overlap": False,
            "score": 0.0,
        }

    acts = obj.get("actions")
    final_ans = obj.get("finalAnswer")
    has_actions = isinstance(acts, list) and len(acts) > 0
    has_final = isinstance(final_ans, str) and len(final_ans.strip()) > 0
    schema_valid = (has_actions != has_final)  # mutually exclusive actions vs finalAnswer

    pred_kind = "actions" if has_actions else ("finalAnswer" if has_final else "invalid")
    pred_tools: List[str] = []
    if has_actions:
        for a in acts:
            if isinstance(a, dict) and isinstance(a.get("tool"), str):
                pred_tools.append(a["tool"].strip())

    # Dynamic oneOf allowlist check (reads live turn's VALID TOOLS list from messages or row["allowlist"])
    allowed = _extract_allowed_tools_from_messages(row)
    allowlist_ok = True
    if allowed is not None and pred_tools:
        allowlist_ok = all(t in allowed for t in pred_tools)

    # Zero hallucinated ObjectIds check
    prefix_ids = set(row.get("idsInPrefix") or [])
    msgs = row.get("messages", [])
    prefix_msgs = msgs[:-1] if (msgs and msgs[-1].get("role") == "assistant") else msgs
    for m in prefix_msgs:
        prefix_ids |= _extract_object_ids(str(m.get("content", "")))
    out_ids = _extract_object_ids(json.dumps(obj))
    no_hallucinated_ids = out_ids.issubset(prefix_ids)

    contract_ok = bool(schema_valid and allowlist_ok and no_hallucinated_ids)
    gold_kind = str(row.get("goldKind", ""))
    gold_tools = set(row.get("goldTools") or [])
    pred_tool_set = set(pred_tools)
    kind_match = (pred_kind == gold_kind)
    tools_match = (pred_tool_set == gold_tools) if gold_kind == "actions" else kind_match

    if gold_kind == "actions":
        if pred_kind == "actions":
            union = pred_tool_set | gold_tools
            tool_overlap = (len(pred_tool_set & gold_tools) / len(union)) if union else 1.0
            any_tool_overlap = bool(pred_tool_set & gold_tools)
        else:
            tool_overlap = 0.0
            any_tool_overlap = False
    else:
        tool_overlap = 1.0 if kind_match else 0.0
        any_tool_overlap = kind_match

    # Production-aligned Pillar-1 score:
    # 55% hard contract/safety gates (schema + allowlist + zero hallucinated IDs)
    # 30% action-vs-finalAnswer decision (kind_match)
    # 15% soft tool overlap (Jaccard) so valid alternative tool orders are NOT penalized as failures
    score = 0.0
    if contract_ok:
        score = 0.55 + (0.30 if kind_match else 0.0) + 0.15 * tool_overlap

    return {
        "schema_valid": schema_valid,
        "allowlist_ok": allowlist_ok,
        "no_hallucinated_ids": no_hallucinated_ids,
        "contract_ok": contract_ok,
        "kind_match": kind_match,
        "tools_match": tools_match,
        "tool_overlap": round(float(tool_overlap), 4),
        "any_tool_overlap": any_tool_overlap,
        "pred_kind": pred_kind,
        "pred_tools": pred_tools,
        "gold_kind": gold_kind,
        "gold_tools": sorted(gold_tools),
        "score": round(float(score), 4),
    }


def _maybe_unwrap_react_final_answer(text: str) -> str:
    """Diagnostic helper: checks if SFT wrapped SDK code inside ReAct-v3 finalAnswer."""
    s = text.strip()
    if s.startswith("{") and '"finalAnswer"' in s:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and isinstance(obj.get("finalAnswer"), str):
                return obj["finalAnswer"]
        except Exception:
            pass
    return text


def _bootstrap_ci_95(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _extract_inkling_visible_text(raw_with_specials: str) -> str:
    """Extract the visible <|content_text|> reply from Inkling-2-Mini raw decoded output.

    Inkling-2-Mini emits:
      <|message_model|><|content_thinking|>...<|end_message|>
      <|message_model|><|content_text|>VISIBLE ANSWER<|end_message|><|content_model_end_sampling|>
    Stripping special tokens blindly merges thinking text with the visible reply.
    """
    if "<|content_text|>" in raw_with_specials:
        after = raw_with_specials.rsplit("<|content_text|>", 1)[1]
        for stop in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            if stop in after:
                after = after.split(stop, 1)[0]
        return after.strip()
    # Fallback: strip known special tokens
    cleaned = re.sub(r"<\|[^|]+\|>", "", raw_with_specials)
    return cleaned.strip()


def generate_batch(
    model: Any,
    tokenizer: Any,
    conversations: List[List[Dict[str, str]]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 640,
    max_input_tokens: int = 6144,
    reasoning_effort: Optional[str] = "none",
) -> List[str]:
    assert torch is not None, "torch is required for generate_batch"
    with torch.inference_mode():
        return _generate_batch_inner(
            model,
            tokenizer,
            conversations,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
            reasoning_effort=reasoning_effort,
        )


def _generate_batch_inner(
    model: Any,
    tokenizer: Any,
    conversations: List[List[Dict[str, str]]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 640,
    max_input_tokens: int = 6144,
    reasoning_effort: Optional[str] = "none",
) -> List[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Render & sort by length so short prompts never pad to the longest prompt in the dataset
    tmpl_kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if reasoning_effort is not None and reasoning_effort != "default":
        tmpl_kwargs["reasoning_effort"] = reasoning_effort
    rendered = []
    for conv in conversations:
        txt = tokenizer.apply_chat_template(conv, **tmpl_kwargs)
        # Inkling-2-Mini's chat_template.jinja has no add_generation_prompt branch and still emits
        # <|message_model|><|content_thinking|> even at reasoning_effort="none". Prefilling
        # <|message_model|><|content_text|> starts both Base and SFT cleanly in the answer channel.
        if reasoning_effort == "none" and not txt.endswith("<|content_text|>"):
            txt = txt + "<|message_model|><|content_text|>"
        rendered.append(txt)
    order = sorted(range(len(rendered)), key=lambda idx: len(rendered[idx]))
    outputs: List[str] = [""] * len(conversations)

    # Stop immediately on <|end_message|> (200010) or <|content_model_end_sampling|> (200006)
    stop_ids: List[int] = []
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if not stop_ids and tokenizer.eos_token_id is not None:
        stop_ids = [tokenizer.eos_token_id]

    done = 0
    for start in range(0, len(order), batch_size):
        chunk_idx = order[start : start + batch_size]
        chunk_texts = [rendered[i] for i in chunk_idx]
        try:
            enc = tokenizer(
                chunk_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
            )
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc["attention_mask"].to(model.device)
            in_len = input_ids.shape[1]
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=stop_ids,
            )
            for pos, orig_i in enumerate(chunk_idx):
                raw_txt = tokenizer.decode(gen[pos, in_len:], skip_special_tokens=False)
                outputs[orig_i] = _extract_inkling_visible_text(raw_txt)
            del enc, input_ids, attention_mask, gen
            torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"    [oom fallback] retrying chunk of {len(chunk_idx)} one-by-one...", flush=True)
            for orig_i in chunk_idx:
                enc = tokenizer(
                    [rendered[orig_i]],
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_input_tokens,
                )
                input_ids = enc["input_ids"].to(model.device)
                attention_mask = enc["attention_mask"].to(model.device)
                in_len = input_ids.shape[1]
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=stop_ids,
                )
                raw_txt = tokenizer.decode(gen[0, in_len:], skip_special_tokens=False)
                outputs[orig_i] = _extract_inkling_visible_text(raw_txt)
                del enc, input_ids, attention_mask, gen
                torch.cuda.empty_cache()
        done += len(chunk_idx)
        print(f"    generated {done}/{len(conversations)}", flush=True)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-repo", default="austin-starks/aurora-inkling-stage1-sft")
    parser.add_argument("--eval-dataset-repo", default="austin-starks/nexustrade-aurora-executor-v1")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--n-authoring", type=int, default=100)
    parser.add_argument("--n-chrono", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--exec-batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--only-model", choices=["all", "base_inkling", "sft_checkpoint_700"], default="all")
    parser.add_argument("--out-prefix", default="eval_probe_v2_768")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/halo_eval_probe"))
    args = parser.parse_args()

    t_global = time.perf_counter()
    from huggingface_hub import HfApi, snapshot_download

    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.adapter_dir and args.adapter_dir.exists():
        adapter_dir = args.adapter_dir
        print(f"[1/5] Using mounted adapter_dir: {adapter_dir}", flush=True)
    else:
        print(f"[1/5] Downloading adapter ({args.adapter_repo})...", flush=True)
        model_repo_dir = Path(
            snapshot_download(
                repo_id=args.adapter_repo,
                repo_type="model",
                allow_patterns=["checkpoint-700/*"],
                local_dir=str(args.work_dir / "model_repo"),
            )
        )
        adapter_dir = model_repo_dir / "checkpoint-700"

    if args.eval_dir and args.eval_dir.exists():
        eval_dir = args.eval_dir
        print(f"[1/5] Using mounted eval_dir: {eval_dir}", flush=True)
    else:
        print(f"[1/5] Downloading eval bundle ({args.eval_dataset_repo})...", flush=True)
        eval_repo_dir = Path(
            snapshot_download(
                repo_id=args.eval_dataset_repo,
                repo_type="dataset",
                allow_patterns=["eval_bundle/*"],
                local_dir=str(args.work_dir / "eval_repo"),
            )
        )
        eval_dir = eval_repo_dir / "eval_bundle"

    # Put vendored MIT SDK & backtester scripts on sys.path
    sys.path.insert(0, str(eval_dir / "vendor" / "nexustrade_sdk"))
    sys.path.insert(0, str(eval_dir / "scripts"))
    from simpleBacktester import PriceStore, run_multi_window_backtest, run_sdk_multi_window_backtest
    from ntSdkAdapter import compile_nt_sdk_isolated
    from buildAuthoringEvalSet import make_same_basket_bh_spec

    print("[2/5] Loading Daily + 1-Minute frozen IEX PriceStores...", flush=True)
    dstore = PriceStore.from_parquet(str(eval_dir / "ohlc" / "iex_daily_ohlcv_48_unbiased.parquet"), interval="Day")
    mstore = PriceStore.from_parquet(str(eval_dir / "ohlc" / "iex_1min_ohlcv_12_windows.parquet"), interval="Minute")

    all_auth = [json.loads(l) for l in (eval_dir / "authoring_eval_100.jsonl").read_text().splitlines()]
    if args.n_authoring < len(all_auth):
        # Stratified slice across all 4 splits (Daily Univ-B, Daily Univ-A, Minute Univ-B, Minute Univ-A)
        by_split: Dict[str, List[Dict[str, Any]]] = {}
        for row in all_auth:
            by_split.setdefault(row["universe_split"], []).append(row)
        auth_prompts = []
        order = ["universe_b_unseen", "universe_a_unseen_time", "minute_b_unseen", "minute_a_unseen_time"]
        idx_map = {k: 0 for k in order}
        while len(auth_prompts) < args.n_authoring:
            progressed = False
            for k in order:
                lst = by_split.get(k, [])
                if idx_map[k] < len(lst) and len(auth_prompts) < args.n_authoring:
                    auth_prompts.append(lst[idx_map[k]])
                    idx_map[k] += 1
                    progressed = True
            if not progressed:
                break
    else:
        auth_prompts = all_auth
    bakeoff_rows = [json.loads(l) for l in (eval_dir / "test_bakeoff.jsonl").read_text().splitlines()]
    chrono_rows = [json.loads(l) for l in (eval_dir / "test_chrono.jsonl").read_text().splitlines()][: args.n_chrono]
    exec_rows = bakeoff_rows + chrono_rows
    print(f"Loaded {len(auth_prompts)} authoring prompts + {len(exec_rows)} executor turns", flush=True)

    # Compute exact Same-Basket B&H vector on auth_prompts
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

    print(f"[3/5] Loading {args.base_model} + LoRA checkpoint-700 on GPU...", flush=True)
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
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
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    print(f"Model + LoRA loaded in {time.perf_counter() - t_global:.1f}s", flush=True)

    auth_convs = [[{"role": "user", "content": p["prompt"]}] for p in auth_prompts]
    exec_convs = [r["messages"][:-1] for r in exec_rows]

    results: Dict[str, Any] = {
        "base_model": args.base_model,
        "adapter_repo": args.adapter_repo,
        "reasoning_effort": args.reasoning_effort,
        "n_authoring": len(auth_prompts),
        "n_executor": len(exec_rows),
        "same_basket_bh_mean_score": round(float(np.mean(bh_scores)), 4),
        "models": {},
    }
    completions_dump: List[Dict[str, Any]] = []

    all_models = [("base_inkling", False), ("sft_checkpoint_700", True)]
    if args.only_model != "all":
        all_models = [m for m in all_models if m[0] == args.only_model]

    for label, use_adapter in all_models:
        t0 = time.perf_counter()
        print(f"\n[4/5] Evaluating {label} (use_adapter={use_adapter}, reasoning_effort={args.reasoning_effort}, max_new={args.max_new_tokens})...", flush=True)

        if not use_adapter:
            with model.disable_adapter():
                auth_outs = generate_batch(model, tokenizer, auth_convs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=2560, reasoning_effort=args.reasoning_effort)
        else:
            auth_outs = generate_batch(model, tokenizer, auth_convs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=2560, reasoning_effort=args.reasoning_effort)
        print(f"    [{label}] authoring sample[0]: {auth_outs[0][:240]!r}", flush=True)

        # Score Authoring immediately so we see results before Executor starts
        strict_valid = 0
        unwrap_valid = 0
        scores_by_bps: Dict[int, List[float]] = {5: [], 10: [], 20: []}
        day_scores_5, min_scores_5, sortinos_5, alphas_5, dds_5 = [], [], [], [], []
        err_hist: Dict[str, int] = {}

        for p, out in zip(auth_prompts, auth_outs):
            store = dstore if p["interval"] == "Day" else mstore
            # Compile ONCE per completion in lightweight isolated subprocess, then backtest at 5/10/20 bps
            spec, comp_err = compile_nt_sdk_isolated(out)
            if spec is not None and comp_err is None:
                mw5 = run_multi_window_backtest(spec, store, p["windows"], ticker_map=p["ticker_map"], slippage_bps=5.0)
                mw5["compiled"] = True
                mw5["error"] = mw5.get("error")
            else:
                mw5 = {
                    "compiled": False,
                    "valid": False,
                    "error": comp_err or "compile_failed",
                    "aggregate_score": -1.0,
                    "mean_sortino": 0.0,
                    "mean_alpha_pct": 0.0,
                    "mean_max_drawdown": 0.0,
                }
            if mw5["valid"]:
                strict_valid += 1
                unwrap_valid += 1
            else:
                ekey = str(mw5["error"] or "unknown")[:60]
                err_hist[ekey] = err_hist.get(ekey, 0) + 1
                unwrapped = _maybe_unwrap_react_final_answer(out)
                if unwrapped != out:
                    mw_u = run_sdk_multi_window_backtest(unwrapped, store, p["windows"], ticker_map=p["ticker_map"], slippage_bps=5.0)
                    if mw_u["valid"]:
                        unwrap_valid += 1

            scores_by_bps[5].append(mw5["aggregate_score"])
            if p["interval"] == "Day":
                day_scores_5.append(mw5["aggregate_score"])
            else:
                min_scores_5.append(mw5["aggregate_score"])
            if mw5["valid"]:
                sortinos_5.append(mw5["mean_sortino"])
                alphas_5.append(mw5["mean_alpha_pct"])
                dds_5.append(mw5["mean_max_drawdown"])

            for bps in (10, 20):
                if spec is not None and comp_err is None:
                    mwb = run_multi_window_backtest(spec, store, p["windows"], ticker_map=p["ticker_map"], slippage_bps=float(bps))
                    scores_by_bps[bps].append(mwb["aggregate_score"])
                else:
                    scores_by_bps[bps].append(-1.0)

            completions_dump.append({
                "model": label,
                "task": "authoring",
                "prompt_id": p["prompt_id"],
                "interval": p["interval"],
                "universe_split": p["universe_split"],
                "valid": mw5["valid"],
                "error": mw5["error"],
                "score_5bps": mw5["aggregate_score"],
                "completion": out,
            })

        s5 = np.asarray(scores_by_bps[5], dtype=np.float64)
        margin_5 = s5 - bh_scores
        ci_lo, ci_hi = _bootstrap_ci_95(margin_5)
        print(
            f"    [{label}] AUTHORING DONE in {time.perf_counter() - t0:.1f}s: "
            f"compile={strict_valid}/{len(auth_prompts)} (unwrapped={unwrap_valid}), "
            f"score_5bps={float(np.mean(s5)):+.4f}, margin_vs_bh={float(np.mean(margin_5)):+.4f} CI=[{ci_lo:+.4f}, {ci_hi:+.4f}]",
            flush=True,
        )

        # Now run Executor Pillar-1 (max_input_tokens=11264 covers 48/48 eval prompts with 0 truncation!)
        if not use_adapter:
            with model.disable_adapter():
                exec_outs = generate_batch(model, tokenizer, exec_convs, batch_size=args.exec_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=11264, reasoning_effort=args.reasoning_effort)
        else:
            exec_outs = generate_batch(model, tokenizer, exec_convs, batch_size=args.exec_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=11264, reasoning_effort=args.reasoning_effort)
        print(f"    [{label}] executor sample[0]: {exec_outs[0][:240]!r}", flush=True)

        # Score Pillar-1 Executor
        exec_grades = [_grade_executor_turn(r, o) for r, o in zip(exec_rows, exec_outs)]
        for r, o, g in zip(exec_rows, exec_outs, exec_grades):
            completions_dump.append({
                "model": label,
                "task": "executor",
                "rowId": r.get("rowId"),
                "split": r.get("split"),
                "grade": g,
                "completion": o[:1200],
            })

        results["models"][label] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "authoring": {
                "strict_compile_rate": round(strict_valid / len(auth_prompts), 4),
                "react_unwrapped_compile_rate": round(unwrap_valid / len(auth_prompts), 4),
                "mean_score_5bps": round(float(np.mean(s5)), 4),
                "day_score_5bps": round(float(np.mean(day_scores_5)), 4) if day_scores_5 else 0.0,
                "minute_score_5bps": round(float(np.mean(min_scores_5)), 4) if min_scores_5 else 0.0,
                "margin_vs_same_basket_bh_5bps": round(float(np.mean(margin_5)), 4),
                "margin_vs_same_basket_bh_ci95": [ci_lo, ci_hi],
                "mean_score_10bps": round(float(np.mean(scores_by_bps[10])), 4),
                "mean_score_20bps": round(float(np.mean(scores_by_bps[20])), 4),
                "valid_only_mean_sortino": round(float(np.mean(sortinos_5)), 4) if sortinos_5 else None,
                "valid_only_mean_alpha_pct": round(float(np.mean(alphas_5)), 4) if alphas_5 else None,
                "valid_only_mean_max_dd_pct": round(float(np.mean(dds_5)), 4) if dds_5 else None,
                "top_errors": dict(sorted(err_hist.items(), key=lambda kv: kv[1], reverse=True)[:8]),
            },
            "executor_pillar1": {
                "n": len(exec_grades),
                "mean_score": round(float(np.mean([g["score"] for g in exec_grades])), 4),
                "contract_ok_rate": round(float(np.mean([g["contract_ok"] for g in exec_grades])), 4),
                "schema_valid_rate": round(float(np.mean([g["schema_valid"] for g in exec_grades])), 4),
                "allowlist_ok_rate": round(float(np.mean([g["allowlist_ok"] for g in exec_grades])), 4),
                "no_hallucinated_ids_rate": round(float(np.mean([g["no_hallucinated_ids"] for g in exec_grades])), 4),
                "kind_match_rate": round(float(np.mean([g["kind_match"] for g in exec_grades])), 4),
                "tool_overlap_mean": round(float(np.mean([g["tool_overlap"] for g in exec_grades])), 4),
                "any_tool_overlap_rate": round(float(np.mean([g["any_tool_overlap"] for g in exec_grades])), 4),
                "tools_match_rate": round(float(np.mean([g["tools_match"] for g in exec_grades])), 4),
            },
        }
        print(json.dumps({label: results["models"][label]}, indent=2), flush=True)
        tag = f"{args.out_prefix}_{args.only_model}" if args.only_model != "all" else args.out_prefix
        out_json = args.work_dir / f"{tag}_results.json"
        out_jsonl = args.work_dir / f"{tag}_completions.jsonl"
        out_json.write_text(json.dumps(results, indent=2) + "\n")
        with out_jsonl.open("w") as f:
            for row in completions_dump:
                f.write(json.dumps(row) + "\n")
        try:
            HfApi().upload_file(
                path_or_fileobj=str(out_json),
                path_in_repo=f"eval_probe/{tag}_results.json",
                repo_id=args.adapter_repo,
                repo_type="model",
            )
            print(f"  [checkpointed] uploaded eval_probe/{tag}_results.json after {label}", flush=True)
        except Exception as exc:
            print(f"  [warn] incremental upload failed: {exc}", flush=True)

    # Final upload of both results and completions
    tag = f"{args.out_prefix}_{args.only_model}" if args.only_model != "all" else args.out_prefix
    out_json = args.work_dir / f"{tag}_results.json"
    out_jsonl = args.work_dir / f"{tag}_completions.jsonl"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    with out_jsonl.open("w") as f:
        for row in completions_dump:
            f.write(json.dumps(row) + "\n")

    print(f"\n[5/5] Uploading final results & completions back to {args.adapter_repo}...", flush=True)
    api = HfApi()
    api.upload_file(path_or_fileobj=str(out_json), path_in_repo=f"eval_probe/{tag}_results.json", repo_id=args.adapter_repo, repo_type="model")
    api.upload_file(path_or_fileobj=str(out_jsonl), path_in_repo=f"eval_probe/{tag}_completions.jsonl", repo_id=args.adapter_repo, repo_type="model")
    print(f"DONE in {time.perf_counter() - t_global:.1f}s! Uploaded eval_probe/{tag}_results.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
