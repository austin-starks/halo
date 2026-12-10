"""
Modal 4x B200 Parallel Rollout Generator for Role-1 Planner V1 (200 x K=6) + Extra Role-2 Executor (40 x K=4).

Reuses the EXACT cached `halo:blackwell-1.3.0` image & Volume v2 (`halo-runs`, with Inkling-2-Mini cached
in `/mnt/halo/hf`) and `stage16_3role_v1` adapter for instant boot (~20s load, zero image rebuild).
Runs `executor_guard` FIRST (~5 min/shard), then 6 Planner V1 waves (`T=0.70..0.95`, `max_new_tokens=1024`),
checkpointing every single wave to HF (`round2_v2/rollouts/r2_3role_plan_exec_b200/shard_{i}_of_4.jsonl`).

Usage (ONLY after Austin's explicit compute-spend-gate approval):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --python 3.11 --with 'modal[api-proxy-support]' \
    python3 scripts/runModalCli.py run --detach scripts/modalGeneratePlannerExecRollouts.py --shards 0,1,2,3 --num-shards 4
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

app = modal.App("aurora-round2-3role-planner-exec-rollouts")

# Exact same image definition -> 100% Modal cache hit!
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ADAPTER_REPO = "austin-starks/aurora-inkling-stage16-3role-sft"
ADAPTER_SUBDIR = "stage16_3role_v1"
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"
PROMPTS_REMOTE = "round2_v2/prompts/planner_plus_exec_rollout_pool_240.jsonl"


def _extract_inkling_visible_text(raw_with_specials: str) -> str:
    if "<|content_text|>" in raw_with_specials:
        after = raw_with_specials.rsplit("<|content_text|>", 1)[1]
        for stop in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            if stop in after:
                after = after.split(stop, 1)[0]
        return after.strip()
    return re.sub(r"<\|[^|]+\|>", "", raw_with_specials).strip()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=45 * 60,  # Hard 45m kill-switch ($4.69/shard max = $18.75 max across 4 shards)
)
def run_planner_exec_shard(
    shard_idx: int = 0,
    num_shards: int = 4,
    planner_generations: int = 6,
    exec_generations: int = 4,
    planner_batch_size: int = 10,
    exec_batch_size: int = 4,
    planner_max_new_tokens: int = 1024,
    exec_max_new_tokens: int = 1536,
    max_input_tokens: int = 9216,
    run_tag: str = "r2_3role_plan_exec_b200",
    seed: int = 2026120317,
) -> Dict[str, Any]:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import sys

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import torch
    from halo.model_loading.model_preparation import (
        apply_family_patches,
        auto_load_model,
        resolve_build_config,
    )
    from halo.model_loading.tokenizer_setup import (
        load_processing_class,
        resolve_tokenizer,
    )
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from peft import PeftModel

    t0 = time.perf_counter()
    for subdir in ("hf", "hf/datasets", "tmp", "rollouts"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    prompts_local = Path(
        hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=PROMPTS_REMOTE,
            local_dir="/tmp/r3_prompts",
        )
    )
    all_prompts = [json.loads(l) for l in prompts_local.read_text(encoding="utf-8").splitlines() if l.strip()]
    shard_prompts = [r for i, r in enumerate(all_prompts) if i % num_shards == shard_idx]
    plan_prompts = [r for r in shard_prompts if r.get("task_type") == "planner_v1"]
    exec_prompts = [r for r in shard_prompts if r.get("task_type") == "executor_guard"]

    print(
        f"[1/3] Modal B200 Planner+Exec Shard {shard_idx}/{num_shards}: "
        f"{len(shard_prompts)} prompts (Planner={len(plan_prompts)} x K={planner_generations}, "
        f"Exec={len(exec_prompts)} x K={exec_generations})",
        flush=True,
    )

    adapter_dir = Path(
        snapshot_download(
            repo_id=ADAPTER_REPO,
            allow_patterns=[f"{ADAPTER_SUBDIR}/*"],
            local_dir="/tmp/stage16_adapter",
        )
    ) / ADAPTER_SUBDIR

    cfg = resolve_build_config(BASE_MODEL, revision=PINNED_REV, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(BASE_MODEL, trust_remote_code=True, revision=PINNED_REV)
    tokenizer = resolve_tokenizer(proc)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base = auto_load_model(
        BASE_MODEL,
        revision=PINNED_REV,
        trust_remote_code=True,
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    model.eval()
    load_secs = time.perf_counter() - t0
    print(f"[2/3] Merged Stage-1.6 ready in {load_secs:.1f}s", flush=True)

    stop_ids: List[int] = []
    for tok_s in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if not stop_ids and tokenizer.eos_token_id is not None:
        stop_ids = [int(tokenizer.eos_token_id)]

    api = HfApi()
    out_local = Path(f"/mnt/halo/rollouts/{run_tag}_shard_{shard_idx}_of_{num_shards}.jsonl")
    repo_dst = f"round2_v2/rollouts/{run_tag}/shard_{shard_idx}_of_{num_shards}.jsonl"

    results: Dict[str, List[str]] = {}
    for r in plan_prompts:
        results[r["prompt_id"]] = [""] * planner_generations
    for r in exec_prompts:
        results[r["prompt_id"]] = [""] * exec_generations

    def _save_and_upload(tag: str) -> None:
        lines = []
        for r in shard_prompts:
            pid = r["prompt_id"]
            lines.append(
                json.dumps(
                    {
                        "prompt_id": pid,
                        "task_type": r["task_type"],
                        "completions": results[pid],
                    },
                    ensure_ascii=False,
                )
            )
        out_local.write_text("\n".join(lines) + "\n", encoding="utf-8")
        volume.commit()
        for attempt in range(4):
            try:
                api.upload_file(
                    path_or_fileobj=str(out_local),
                    path_in_repo=repo_dst,
                    repo_id=DATASET_REPO,
                    repo_type="dataset",
                    commit_message=f"Checkpoint {run_tag} shard {shard_idx}/{num_shards} ({tag})",
                )
                print(f"  [checkpointed {tag}] -> {DATASET_REPO}/{repo_dst}", flush=True)
                return
            except Exception as e:
                print(f"  [warn upload {attempt+1}/4] {e}", flush=True)
                time.sleep(2.0 * (attempt + 1))

    def _run_group(group_name: str, rows: List[Dict[str, Any]], k_gens: int, temps: List[float], bs: int, max_new: int) -> None:
        if not rows:
            return
        texts = [
            tokenizer.apply_chat_template(
                r["messages"],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="none",
            )
            for r in rows
        ]
        t_start = time.perf_counter()
        done_cnt = 0
        for g in range(k_gens):
            temp = temps[min(g, len(temps) - 1)]
            t_wave = time.perf_counter()
            torch.manual_seed(seed + shard_idx * 1009 + g * 97)
            torch.cuda.manual_seed_all(seed + shard_idx * 1009 + g * 97)
            i = 0
            cur_bs = bs
            while i < len(rows):
                chunk_t = texts[i : i + cur_bs]
                chunk_r = rows[i : i + cur_bs]
                enc = tokenizer(
                    chunk_t,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_input_tokens,
                ).to(model.device)
                in_len = enc["input_ids"].shape[1]
                try:
                    with torch.inference_mode():
                        gen = model.generate(
                            **enc,
                            max_new_tokens=max_new,
                            do_sample=True,
                            temperature=temp,
                            top_p=0.95,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=stop_ids,
                        )
                    new_toks = gen[:, in_len:]
                    for j, r in enumerate(chunk_r):
                        raw = tokenizer.decode(new_toks[j], skip_special_tokens=False)
                        results[r["prompt_id"]][g] = _extract_inkling_visible_text(raw)
                    print(f"    ok {group_name} bs={len(chunk_r)} in={in_len} out={new_toks.shape[1]}", flush=True)
                    i += len(chunk_r)
                    done_cnt += len(chunk_r)
                    del enc, gen, new_toks
                except torch.cuda.OutOfMemoryError:
                    del enc
                    gc.collect()
                    torch.cuda.empty_cache()
                    if cur_bs <= 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    print(f"    [OOM -> bs={cur_bs}]", flush=True)
            print(
                f"  [{group_name} g={g} T={temp:.2f}] {done_cnt}/{len(rows)*k_gens} "
                f"(wave={time.perf_counter()-t_wave:.1f}s, total={time.perf_counter()-t_start:.1f}s)",
                flush=True,
            )
            _save_and_upload(f"{group_name}_g{g}_T{temp:.2f}")

    # Run Extra Role-2 Executor FIRST (~5 min), then Role-1 Planner V1 (6 waves)
    _run_group("role2_exec_extra", exec_prompts, exec_generations, [0.70, 0.80, 0.90, 1.00], exec_batch_size, exec_max_new_tokens)
    _run_group("role1_planner_v1", plan_prompts, planner_generations, [0.70, 0.75, 0.80, 0.85, 0.90, 0.95], planner_batch_size, planner_max_new_tokens)
    _save_and_upload("FINAL")

    total_secs = time.perf_counter() - t0
    nonempty = sum(sum(1 for c in v if c.strip()) for v in results.values())
    expected = len(plan_prompts) * planner_generations + len(exec_prompts) * exec_generations
    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "prompts": len(shard_prompts),
        "completions_nonempty": nonempty,
        "completions_expected": expected,
        "total_secs": round(total_secs, 1),
        "est_usd_b200": round((total_secs / 3600.0) * 6.25, 2),
        "repo_dst": f"{DATASET_REPO}/{repo_dst}",
    }
    print(f"[3/3] SHARD COMPLETE: {json.dumps(summary)}", flush=True)
    return summary


@app.local_entrypoint()
def main(shards: str = "0,1,2,3", num_shards: int = 4, run_tag: str = "r2_3role_plan_exec_b200") -> None:
    shard_list = [int(x.strip()) for x in shards.split(",") if x.strip()]
    print(f"Spawning {len(shard_list)} parallel Modal B200 Planner+Exec shards: {shard_list} (of {num_shards})...", flush=True)
    outs = list(
        run_planner_exec_shard.map(
            shard_list,
            kwargs={"num_shards": num_shards, "run_tag": run_tag},
        )
    )
    print("\n=== ALL PLANNER+EXEC SHARDS COMPLETE ===")
    print(json.dumps(outs, indent=2))
