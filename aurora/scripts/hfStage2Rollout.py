#!/usr/bin/env python3
"""
Parallel Sharded Stage-2 Rollout Generator for Hugging Face Jobs (free HF credits).

Splits `stage2_authoring_500.jsonl` across `--num-shards` independent H200 jobs
(e.g. 4 shards x 125 prompts x 4 completions = 2,000 completions in ~15-18 min wall clock).
Uses Inkling-2-Mini's exact `<|message_model|><|content_text|>` answer-channel prefill and
`<|end_message|>` / `<|content_model_end_sampling|>` stop tokens so every completion is
clean, concise, and fast.

Uploads `stage2/rollouts/<run_tag>/shard_{i}_of_{n}.jsonl` back to the private HF dataset repo.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


def _extract_inkling_visible_text(raw_with_specials: str) -> str:
    if "<|content_text|>" in raw_with_specials:
        after = raw_with_specials.rsplit("<|content_text|>", 1)[1]
        for stop in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            if stop in after:
                after = after.split(stop, 1)[0]
        return after.strip()
    return re.sub(r"<\|[^|]+\|>", "", raw_with_specials).strip()


def _prompt_to_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    if row["task_type"] == "executor_guard":
        return list(row["messages"])
    return [{"role": "user", "content": row["prompt"]}]


@torch.inference_mode()
def generate_k_per_prompt(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    *,
    num_generations: int = 8,
    exec_generations: int = 4,
    batch_size: int = 64,
    exec_batch_size: int = 5,
    max_new_tokens: int = 768,
    max_input_tokens: int = 11264,
    temperatures: Optional[List[float]] = None,
    top_p: float = 0.95,
    seed: int = 42,
    on_checkpoint: Optional[Any] = None,
) -> Dict[str, List[str]]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    stop_ids: List[int] = []
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if not stop_ids and tokenizer.eos_token_id is not None:
        stop_ids = [tokenizer.eos_token_id]

    # Narrow 0.70-1.00 temperature ladder (avoids >1.1 low-likelihood junk while maximizing useful contrast)
    if not temperatures:
        temperatures = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.00]

    # Expand (prompt, gen_idx, temp) jobs grouped by temperature so every batch uses its exact temp cleanly
    jobs: List[Dict[str, Any]] = []
    results: Dict[str, List[str]] = {}
    for r in rows:
        k = exec_generations if r["task_type"] == "executor_guard" else num_generations
        results[r["prompt_id"]] = [""] * k
        msgs = _prompt_to_messages(r)
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        if not rendered.endswith("<|content_text|>"):
            rendered = rendered + "<|message_model|><|content_text|>"
        for g in range(k):
            t_val = temperatures[g % len(temperatures)]
            jobs.append({
                "prompt_id": r["prompt_id"],
                "task_type": r["task_type"],
                "gen_idx": g,
                "temp": t_val,
                "text": rendered,
                "len": len(rendered),
            })

    short_jobs = [j for j in jobs if j["task_type"] != "executor_guard"]
    long_jobs = [j for j in jobs if j["task_type"] == "executor_guard"]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    def _run_chunk(chunk: List[Dict[str, Any]], t_val: float, max_in: int, max_new: int, label: str) -> None:
        texts = [c["text"] for c in chunk]
        try:
            enc = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_in,
            )
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc["attention_mask"].to(model.device)
            in_len = input_ids.shape[1]
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=t_val,
                top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=stop_ids,
            )
            for pos, item in enumerate(chunk):
                raw_txt = tokenizer.decode(gen[pos, in_len:], skip_special_tokens=False)
                results[item["prompt_id"]][item["gen_idx"]] = _extract_inkling_visible_text(raw_txt)
            del enc, input_ids, attention_mask, gen
            torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) <= 1:
                raise
            mid = len(chunk) // 2
            print(f"  [oom halve] {label} (T={t_val:.2f}): splitting batch {len(chunk)} -> {mid}+{len(chunk)-mid}", flush=True)
            _run_chunk(chunk[:mid], t_val, max_in, max_new, label)
            _run_chunk(chunk[mid:], t_val, max_in, max_new, label)

    def run_bucket(bucket: List[Dict[str, Any]], bs: int, max_in: int, max_new: int, label: str, ckpt_each_temp: bool = False) -> None:
        by_temp: Dict[float, List[Dict[str, Any]]] = {}
        for j in bucket:
            by_temp.setdefault(j["temp"], []).append(j)
        done = 0
        t0 = time.perf_counter()
        for t_val in sorted(by_temp.keys()):
            t_jobs = sorted(by_temp[t_val], key=lambda x: x["len"])
            for start in range(0, len(t_jobs), bs):
                chunk = t_jobs[start : start + bs]
                _run_chunk(chunk, t_val, max_in, max_new, label)
                done += len(chunk)
                print(f"  [{label} T={t_val:.2f}] {done}/{len(bucket)} ({time.perf_counter() - t0:.1f}s)", flush=True)
            if ckpt_each_temp and on_checkpoint is not None:
                on_checkpoint(results, f"{label}_T{t_val:.2f}")

    if short_jobs:
        run_bucket(short_jobs, batch_size, 2560, max_new_tokens, "sdk+corpus", ckpt_each_temp=False)
        if on_checkpoint is not None:
            on_checkpoint(results, "sdk+corpus_done")
    if long_jobs:
        run_bucket(long_jobs, exec_batch_size, max_input_tokens, max_new_tokens, "executor", ckpt_each_temp=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--prompts-jsonl", type=Path, required=True)
    parser.add_argument("--upload-dataset-repo", default="austin-starks/nexustrade-aurora-executor-v1")
    parser.add_argument("--run-tag", default="round1_sft700")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--exec-generations", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--exec-batch-size", type=int, default=5)
    parser.add_argument("--temperatures", type=str, default="0.70,0.75,0.80,0.85,0.90,0.95,1.00,1.00")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/stage2_rollouts"))
    args = parser.parse_args()
    temps = [float(x.strip()) for x in args.temperatures.split(",") if x.strip()]

    t_global = time.perf_counter()
    all_rows = [json.loads(l) for l in args.prompts_jsonl.read_text().splitlines() if l.strip()]
    shard_rows = [r for idx, r in enumerate(all_rows) if idx % args.num_shards == args.shard_idx]
    print(
        f"[1/3] Shard {args.shard_idx}/{args.num_shards}: {len(shard_rows)}/{len(all_rows)} prompts "
        f"x {args.num_generations} = {len(shard_rows) * args.num_generations} completions",
        flush=True,
    )

    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
    from peft import PeftModel

    cfg = resolve_build_config(args.base_model, revision=None, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(args.base_model, trust_remote_code=True, revision=None)
    tokenizer = resolve_tokenizer(proc)
    model = auto_load_model(
        args.base_model,
        trust_remote_code=True,
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    if args.adapter_dir and args.adapter_dir.exists():
        print(f"[2/3] Loading & merging LoRA adapter from {args.adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
        model = model.merge_and_unload()
    model.eval()
    print(f"Model ready (merged) in {time.perf_counter() - t_global:.1f}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"shard_{args.shard_idx}_of_{args.num_shards}.jsonl"
    remote_path = f"stage2/rollouts/{args.run_tag}/{out_file.name}"
    from huggingface_hub import HfApi
    hf_api = HfApi()

    def _save_and_upload(cur_map: Dict[str, List[str]], stage_tag: str) -> None:
        with out_file.open("w") as f:
            for r in shard_rows:
                f.write(
                    json.dumps({
                        "prompt_id": r["prompt_id"],
                        "task_type": r["task_type"],
                        "completions": cur_map[r["prompt_id"]],
                    })
                    + "\n"
                )
        try:
            hf_api.upload_file(
                path_or_fileobj=str(out_file),
                path_in_repo=remote_path,
                repo_id=args.upload_dataset_repo,
                repo_type="dataset",
                commit_message=f"Stage-2 rollout {args.run_tag} shard {args.shard_idx}/{args.num_shards} ({stage_tag})",
            )
            print(f"  [checkpointed] uploaded {remote_path} ({stage_tag}) at {time.perf_counter() - t_global:.1f}s", flush=True)
        except Exception as exc:
            print(f"  [warn] checkpoint upload ({stage_tag}) failed: {exc}", flush=True)

    comp_map = generate_k_per_prompt(
        model,
        tokenizer,
        shard_rows,
        num_generations=args.num_generations,
        exec_generations=args.exec_generations,
        batch_size=args.batch_size,
        exec_batch_size=args.exec_batch_size,
        max_new_tokens=args.max_new_tokens,
        temperatures=temps,
        top_p=args.top_p,
        seed=args.seed + args.shard_idx * 1000,
        on_checkpoint=_save_and_upload,
    )

    print(f"[3/3] Final upload of {out_file.name} to {args.upload_dataset_repo}...", flush=True)
    _save_and_upload(comp_map, "final")
    print(f"DONE shard {args.shard_idx}/{args.num_shards} in {time.perf_counter() - t_global:.1f}s -> {remote_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
