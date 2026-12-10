#!/usr/bin/env python3
"""
Fast Single-Load H200 Gate Evaluation for Stage-1.5 V4 RFT-SFT (GPU generation ONLY; scored locally at $0 GPU).

Runs ONE merged load of `thinkingmachines/Inkling-2-Mini` (pinned rev) + Stage-1.5 V4 r=16 LoRA and generates
100% raw completions across ALL 5 Gate Eval suites (uploading incrementally to private HF after each suite):
  1. `authoring_eval_100` (100 prompts, greedy T=0.0, max_new_tokens=2048)
  2. `constraint_obedience_eval_30` (30 prompts / clean-27, greedy T=0.0, max_new_tokens=2048)
  3. `dev_universe_b` (60 unseen Universe-B IEX prompts, greedy T=0.0, max_new_tokens=2048)
  4. `sampled_t070_constraints` (20 exact Canary Shard-0 constraint prompts + 24 Dev-B constraint prompts = 44 prompts,
     sampled T=0.70, top_p=0.95, seed=42, max_new_tokens=2048 — apples-to-apples vs Canary 55.6% / 50.0%!)
  5. `exec48` (48 held-out compact 16.6k Aurora Executor turns from test_bakeoff + test_chrono, greedy T=0.0,
     max_new_tokens=768, max_input_tokens=11264 — checks non-imitation score + Generate Portfolios over-triggering!)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def _extract_visible(raw: str) -> str:
    if "<|content_text|>" in raw:
        after = raw.rsplit("<|content_text|>", 1)[1]
        for stop in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            if stop in after:
                after = after.split(stop, 1)[0]
        return after.strip()
    return re.sub(r"<\|[^|]+\|>", "", raw).strip()


def _generate_suite(
    model: Any,
    tokenizer: Any,
    conversations: List[List[Dict[str, str]]],
    *,
    batch_size: int,
    max_new_tokens: int,
    max_input_tokens: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 42,
    on_progress: Optional[Any] = None,
) -> List[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rendered = []
    for conv in conversations:
        txt = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
        if not txt.endswith("<|content_text|>"):
            txt = txt + "<|message_model|><|content_text|>"
        rendered.append(txt)

    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    outputs: List[str] = [""] * len(conversations)

    stop_ids: List[int] = []
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if not stop_ids and tokenizer.eos_token_id is not None:
        stop_ids = [int(tokenizer.eos_token_id)]

    do_sample = temperature > 1e-6
    pos = 0
    cur_bs = batch_size
    while pos < len(order):
        chunk_idx = order[pos : pos + cur_bs]
        chunk_txts = [rendered[i] for i in chunk_idx]
        t0 = time.perf_counter()
        try:
            enc = tokenizer(
                chunk_txts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
            ).to(model.device)
            in_len = int(enc["input_ids"].shape[1])
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "eos_token_id": stop_ids,
                "pad_token_id": int(tokenizer.pad_token_id),
                "use_cache": True,
            }
            if do_sample:
                torch.manual_seed(seed + pos)
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            with torch.inference_mode():
                gen = model.generate(**enc, **gen_kwargs)
            new_toks = gen[:, in_len:]
            for j, orig_i in enumerate(chunk_idx):
                raw = tokenizer.decode(new_toks[j], skip_special_tokens=False)
                outputs[orig_i] = _extract_visible(raw)
            print(
                f"    batch {pos+len(chunk_idx)}/{len(order)} (bs={len(chunk_idx)}, in={in_len} tok, "
                f"out={int(new_toks.shape[1])} tok, T={temperature}) in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            pos += len(chunk_idx)
            if on_progress is not None and (pos % 16 == 0 or pos == len(order)):
                on_progress(pos, outputs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"    [OOM] halving batch size -> {cur_bs}", flush=True)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-dir", type=str, default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-repo-dir", type=Path, default=Path("/mnt/eval_repo"))
    parser.add_argument("--upload-repo", default="austin-starks/aurora-inkling-stage15-rft-sft")
    parser.add_argument("--run-tag", default="stage15_v4")
    parser.add_argument("--sdk-batch-size", type=int, default=48)
    parser.add_argument("--planner-batch-size", type=int, default=8)
    parser.add_argument("--exec-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--planner-max-new-tokens", type=int, default=1024)
    parser.add_argument("--exec-max-new-tokens", type=int, default=1536)
    parser.add_argument("--suites", default="authoring_eval_100,constraint_eval_30,dev_universe_b_t0,sampled_t070_constraints,exec48")
    args = parser.parse_args()
    suite_set = {s.strip() for s in args.suites.split(",") if s.strip()}

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    t_all = time.perf_counter()

    eval_bundle = args.eval_repo_dir / "eval_bundle"
    r2_prompts = args.eval_repo_dir / "round2_v2" / "prompts"

    auth_rows = [json.loads(l) for l in (eval_bundle / "authoring_eval_100.jsonl").read_text().splitlines() if l.strip()]
    const_rows = [json.loads(l) for l in (eval_bundle / "constraint_obedience_eval_30.jsonl").read_text().splitlines() if l.strip()]
    dev_b_rows = [json.loads(l) for l in (r2_prompts / "round2_eval_dev_universe_b_v2.jsonl").read_text().splitlines() if l.strip()]
    r2_train_rows = [json.loads(l) for l in (r2_prompts / "round2_train_prompts_v2.jsonl").read_text().splitlines() if l.strip()]
    # Exact Canary Shard-0 constraint prompts (i % 8 == 0 and task_type == 'constraint') + all Dev-B constraint prompts!
    canary_s0_const = [r for i, r in enumerate(r2_train_rows) if (i % 8 == 0) and r.get("task_type") == "constraint"]
    dev_b_const = [r for r in dev_b_rows if r.get("task_type") == "constraint"]

    bakeoff_rows = [json.loads(l) for l in (eval_bundle / "test_bakeoff.jsonl").read_text().splitlines() if l.strip()]
    chrono_rows = [json.loads(l) for l in (eval_bundle / "test_chrono.jsonl").read_text().splitlines() if l.strip()][:24]
    exec_rows = bakeoff_rows + chrono_rows

    stage16_dir = args.eval_repo_dir / "stage16"
    planner_chrono_rows: List[Dict[str, Any]] = []
    planner_val_rows: List[Dict[str, Any]] = []
    if "planner_chrono_39" in suite_set:
        planner_chrono_rows = [json.loads(l) for l in (stage16_dir / "planner_v1_eval_chrono.jsonl").read_text().splitlines() if l.strip()]
    if "planner_val_63" in suite_set:
        planner_val_rows = [json.loads(l) for l in (stage16_dir / "planner_v1_eval_val.jsonl").read_text().splitlines() if l.strip()]

    print(
        f"[1/3] Loaded suites: auth100={len(auth_rows)}, const30={len(const_rows)}, devB={len(dev_b_rows)}, "
        f"T070_const={len(canary_s0_const)}+{len(dev_b_const)}, exec48={len(exec_rows)}, "
        f"planner_chrono={len(planner_chrono_rows)}, planner_val={len(planner_val_rows)}",
        flush=True,
    )

    for p in ("/workspace",):
        if p not in sys.path:
            sys.path.insert(0, p)

    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
    from huggingface_hub import HfApi
    from peft import PeftModel

    print(f"[2/3] Loading {args.base_model}@{PINNED_REV[:8]} + merging {args.adapter_dir}...", flush=True)
    cfg = resolve_build_config(args.base_model, revision=PINNED_REV, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(args.base_model, trust_remote_code=True, revision=PINNED_REV)
    tokenizer = resolve_tokenizer(proc)
    base_model = auto_load_model(
        args.base_model,
        revision=PINNED_REV,
        config=cfg,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    if args.adapter_dir and args.adapter_dir.lower() != "none":
        model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
        model = model.merge_and_unload()
    else:
        model = base_model
    model.eval()
    print(f"Model ready on CUDA in {time.perf_counter()-t_all:.1f}s (adapter={args.adapter_dir})!", flush=True)

    out_dir = Path("/tmp/stage15_gate_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    def _save_and_upload(suite_name: str, records: List[Dict[str, Any]]) -> None:
        lp = out_dir / f"{args.run_tag}_{suite_name}.jsonl"
        with lp.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rp = f"{args.run_tag}_gate_eval/{lp.name}"
        api.upload_file(path_or_fileobj=str(lp), path_in_repo=rp, repo_id=args.upload_repo, repo_type="model")
        print(f"  ✓ Uploaded {suite_name} ({len(records)} rows) -> {args.upload_repo}/{rp}", flush=True)

    # Suite 1: authoring_eval_100 (T=0.0, 2048 tok)
    if "authoring_eval_100" in suite_set:
        print("\n[Suite 1/5] authoring_eval_100 (T=0.0, max_new_tokens=2048)...", flush=True)
        outs = _generate_suite(
            model, tokenizer, [[{"role": "user", "content": r["prompt"]}] for r in auth_rows],
            batch_size=args.sdk_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=4096, temperature=0.0,
        )
        _save_and_upload("authoring_eval_100", [
            {"id": r.get("id") or r.get("prompt_id") or f"auth_{i}", "suite": "authoring_eval_100", "temperature": 0.0, "completion": c}
            for i, (r, c) in enumerate(zip(auth_rows, outs))
        ])

    # Suite 2: constraint_obedience_eval_30 / clean-27 (T=0.0, 2048 tok)
    if "constraint_eval_30" in suite_set:
        print("\n[Suite 2/5] constraint_obedience_eval_30 (T=0.0, max_new_tokens=2048)...", flush=True)
        outs = _generate_suite(
            model, tokenizer, [[{"role": "user", "content": r["prompt"]}] for r in const_rows],
            batch_size=args.sdk_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=4096, temperature=0.0,
        )
        _save_and_upload("constraint_eval_30", [
            {"id": r.get("id") or r.get("prompt_id") or f"const_{i}", "suite": "constraint_eval_30", "temperature": 0.0, "completion": c}
            for i, (r, c) in enumerate(zip(const_rows, outs))
        ])

    # Suite 3: Dev-B unseen Universe-B IEX (T=0.0, 2048 tok)
    if "dev_universe_b_t0" in suite_set:
        print("\n[Suite 3/5] dev_universe_b (60 prompts, T=0.0, max_new_tokens=2048)...", flush=True)
        outs = _generate_suite(
            model, tokenizer, [[{"role": "user", "content": r["prompt"]}] for r in dev_b_rows],
            batch_size=args.sdk_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=4096, temperature=0.0,
        )
        _save_and_upload("dev_universe_b_t0", [
            {"prompt_id": r.get("prompt_id") or r.get("id") or f"devb_{i}", "task_type": r.get("task_type"), "suite": "dev_universe_b_t0", "temperature": 0.0, "completion": c}
            for i, (r, c) in enumerate(zip(dev_b_rows, outs))
        ])

    # Suite 3b: Frozen Test-C unseen Universe-C PIT-2024 IEX (T=0.0, 2048 tok)
    if "test_universe_c" in suite_set:
        test_c_rows = [json.loads(l) for l in (r2_prompts / "round2_eval_test_universe_c_pit2024_v2.jsonl").read_text().splitlines() if l.strip()]
        print(f"\n[Suite 3b] test_universe_c ({len(test_c_rows)} prompts, T=0.0, max_new_tokens=2048, seed={args.seed})...", flush=True)
        outs = _generate_suite(
            model, tokenizer, [[{"role": "user", "content": r["prompt"]}] for r in test_c_rows],
            batch_size=args.sdk_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=4096, temperature=0.0, seed=args.seed,
        )
        _save_and_upload("test_universe_c", [
            {"prompt_id": r.get("prompt_id") or r.get("id") or f"testc_{i}", "task_type": r.get("task_type"), "suite": "test_universe_c", "temperature": 0.0, "seed": args.seed, "completion": c}
            for i, (r, c) in enumerate(zip(test_c_rows, outs))
        ])

    # Suite 4: Sampled T=0.70 Multi-Asset Constraint Validity (20 exact Canary S0 + 18 Dev-B = 38 prompts!)
    if "sampled_t070_constraints" in suite_set:
        print("\n[Suite 4/5] sampled_t070_constraints (38 prompts, T=0.70, max_new_tokens=2048)...", flush=True)
        t070_rows = [("canary_s0", r) for r in canary_s0_const] + [("dev_b", r) for r in dev_b_const]
        outs = _generate_suite(
            model, tokenizer, [[{"role": "user", "content": r["prompt"]}] for _, r in t070_rows],
            batch_size=args.sdk_batch_size, max_new_tokens=args.max_new_tokens, max_input_tokens=4096, temperature=0.70, seed=args.seed,
        )
        _save_and_upload("sampled_t070_constraints", [
            {"prompt_id": r.get("prompt_id") or r.get("id") or f"t070_{i}", "source_split": src, "task_type": r.get("task_type"), "suite": "sampled_t070_constraints", "temperature": 0.70, "completion": c}
            for i, ((src, r), c) in enumerate(zip(t070_rows, outs))
        ])

    # Suite 5: exec48 (48 held-out compact 16.6k Executor turns, T=0.0, 768 tok, 11264 max_input)
    if "exec48" in suite_set:
        print("\n[Suite 5/5] exec48 (48 turns, T=0.0, max_new_tokens=768, max_input=11264)...", flush=True)

        def _ckpt_exec(done_cnt: int, cur_outs: List[str]) -> None:
            _save_and_upload("exec48", [
                {"rowId": r.get("rowId") or f"exec_{i}", "suite": "exec48", "temperature": 0.0, "completion": c}
                for i, (r, c) in enumerate(zip(exec_rows, cur_outs))
            ])

        outs = _generate_suite(
            model, tokenizer, [r["messages"][:-1] for r in exec_rows],
            batch_size=args.exec_batch_size, max_new_tokens=args.exec_max_new_tokens, max_input_tokens=11264, temperature=0.0,
            on_progress=_ckpt_exec,
        )
        _ckpt_exec(len(exec_rows), outs)

    # Suite 6: planner_chrono_39 (Role 1 — 39 recent held-out Planner V1 requests, T=0.0, 1024 tok, 10240 max_input)
    if "planner_chrono_39" in suite_set:
        print(f"\n[Suite 6] planner_chrono_39 ({len(planner_chrono_rows)} plans, T=0.0, max_new_tokens={args.planner_max_new_tokens})...", flush=True)

        def _ckpt_pc(done_cnt: int, cur_outs: List[str]) -> None:
            _save_and_upload("planner_chrono_39", [
                {"rowId": r["rowId"], "ep_id": r.get("ep_id"), "suite": "planner_chrono_39", "temperature": 0.0, "completion": c}
                for r, c in zip(planner_chrono_rows, cur_outs)
            ])

        outs = _generate_suite(
            model, tokenizer, [r["messages"][:-1] for r in planner_chrono_rows],
            batch_size=args.planner_batch_size, max_new_tokens=args.planner_max_new_tokens, max_input_tokens=10240, temperature=0.0,
            on_progress=_ckpt_pc,
        )
        _ckpt_pc(len(planner_chrono_rows), outs)

    # Suite 7: planner_val_63 (Role 1 — 63 held-out val Planner V1 requests, T=0.0, 1024 tok, 10240 max_input)
    if "planner_val_63" in suite_set:
        print(f"\n[Suite 7] planner_val_63 ({len(planner_val_rows)} plans, T=0.0, max_new_tokens={args.planner_max_new_tokens})...", flush=True)

        def _ckpt_pv(done_cnt: int, cur_outs: List[str]) -> None:
            _save_and_upload("planner_val_63", [
                {"rowId": r["rowId"], "ep_id": r.get("ep_id"), "suite": "planner_val_63", "temperature": 0.0, "completion": c}
                for r, c in zip(planner_val_rows, cur_outs)
            ])

        outs = _generate_suite(
            model, tokenizer, [r["messages"][:-1] for r in planner_val_rows],
            batch_size=args.planner_batch_size, max_new_tokens=args.planner_max_new_tokens, max_input_tokens=10240, temperature=0.0,
            on_progress=_ckpt_pv,
        )
        _ckpt_pv(len(planner_val_rows), outs)

    print(f"\n[3/3] REQUESTED GATE EVAL SUITES COMPLETE in {time.perf_counter()-t_all:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
