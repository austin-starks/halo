#!/usr/bin/env python3
"""
Fast 8x Modal B200 Role-1 Planner V1 On-Policy Sweep from `round2_3role_v1/checkpoint-250`.
160 zero-overlap Planner prompts (20/shard) x K=4 = 640 completions (~10-12 min total!).
Hard 13m timeout cap per shard ($10.83 max across 8x B200), keeping total Step 1B <= $22.69 (under $22.92 cap!).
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

PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
ADAPTER_REPO = "austin-starks/aurora-inkling-round2-grpo"
ADAPTER_SUBDIR = "round2_3role_v1/checkpoint-250"
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"
PROMPTS_REMOTE = "round3_v1/prompts/round3_plan_exec_prompts_220.jsonl"

app = modal.App("aurora-round3-planner-fast-8xb200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HUB_DISABLE_XET": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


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
    timeout=13 * 60,  # Hard 13m kill-switch ($1.35/shard max = $10.83 max across 8 shards)
)
def run_r3_planner_fast_shard(
    shard_idx: int = 0,
    num_shards: int = 8,
    planner_generations: int = 4,
    planner_batch_size: int = 5,
    planner_max_new_tokens: int = 1024,
    max_input_tokens: int = 9216,
    run_tag: str = "r3_ckpt250_planner_fast_b200",
    seed: int = 2026120409,
) -> Dict[str, Any]:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import sys

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import torch
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from peft import PeftModel

    t0 = time.perf_counter()
    for subdir in ("hf", "hf/datasets", "tmp", "rollouts"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    prompts_local = Path(
        hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename=PROMPTS_REMOTE, local_dir="/tmp/r3_pf_prompts")
    )
    all_plan = [
        r for r in (json.loads(l) for l in prompts_local.read_text(encoding="utf-8").splitlines() if l.strip())
        if r.get("task_type") == "planner_v1"
    ]
    shard_prompts = [r for i, r in enumerate(all_plan) if i % num_shards == shard_idx]
    print(f"[1/3] Fast Planner Shard {shard_idx}/{num_shards}: {len(shard_prompts)} prompts x K={planner_generations}", flush=True)

    adapter_root = Path(
        snapshot_download(
            repo_id=ADAPTER_REPO,
            repo_type="model",
            allow_patterns=[f"{ADAPTER_SUBDIR}/*"],
            local_dir="/tmp/ckpt250_adapter",
        )
    )
    adapter_dir = adapter_root / ADAPTER_SUBDIR
    assert (adapter_dir / "adapter_model.safetensors").exists()

    cfg = resolve_build_config(BASE_MODEL, revision=PINNED_REV, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(BASE_MODEL, trust_remote_code=True, revision=PINNED_REV)
    tokenizer = resolve_tokenizer(proc)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = auto_load_model(
        BASE_MODEL, revision=PINNED_REV, config=cfg, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    model.eval()

    stop_ids: List[int] = []
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if not stop_ids and tokenizer.eos_token_id is not None:
        stop_ids = [int(tokenizer.eos_token_id)]

    rendered: List[tuple[int, Dict[str, Any], str]] = []
    for r in shard_prompts:
        msgs = list(r["messages"])
        if msgs and msgs[-1].get("role") == "assistant":
            msgs = msgs[:-1]
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
        if not txt.endswith("<|content_text|>"):
            txt = txt + "<|message_model|><|content_text|>"
        rendered.append((len(txt), r, txt))
    rendered.sort(key=lambda x: x[0])

    results: Dict[str, List[str]] = {r["prompt_id"]: [""] * planner_generations for r in shard_prompts}
    out_local = Path(f"/mnt/halo/rollouts/{run_tag}_shard_{shard_idx}_of_{num_shards}.jsonl")
    repo_dst = f"round3_v1/rollouts/{run_tag}/shard_{shard_idx}_of_{num_shards}.jsonl"
    api = HfApi()

    def _save_and_upload(tag: str) -> None:
        with out_local.open("w", encoding="utf-8") as f:
            for r in shard_prompts:
                pid = r["prompt_id"]
                f.write(
                    json.dumps(
                        {"prompt_id": pid, "task_type": "planner_v1", "rowId": r.get("rowId"), "completions": results[pid]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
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
                return
            except Exception as e:
                print(f"  [warn upload {attempt+1}/4] {e}", flush=True)
                time.sleep(2.0 * (attempt + 1))

    temps = [0.75, 0.85, 0.92, 1.00]
    for g in range(planner_generations):
        temp = temps[g % len(temps)]
        t_wave = time.perf_counter()
        torch.manual_seed(seed + shard_idx * 1009 + g * 97)
        torch.cuda.manual_seed_all(seed + shard_idx * 1009 + g * 97)
        i = 0
        cur_bs = planner_batch_size
        while i < len(rendered):
            chunk = rendered[i : i + cur_bs]
            chunk_t = [x[2] for x in chunk]
            chunk_r = [x[1] for x in chunk]
            enc = tokenizer(chunk_t, return_tensors="pt", padding=True, truncation=True, max_length=max_input_tokens).to(model.device)
            in_len = enc["input_ids"].shape[1]
            try:
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=planner_max_new_tokens,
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
                i += len(chunk_r)
                del enc, gen, new_toks
            except torch.cuda.OutOfMemoryError:
                del enc
                gc.collect()
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
        print(f"  [planner_fast g={g}/{planner_generations-1} T={temp:.2f}] wave={time.perf_counter()-t_wave:.1f}s", flush=True)
        _save_and_upload(f"g{g}_T{temp:.2f}")

    _save_and_upload("FINAL")
    tot = time.perf_counter() - t0
    nonempty = sum(sum(1 for c in v if c.strip()) for v in results.values())
    return {
        "shard_idx": shard_idx,
        "nonempty": nonempty,
        "expected": len(shard_prompts) * planner_generations,
        "total_secs": round(tot, 1),
        "est_usd_b200": round((tot / 3600.0) * 6.25, 2),
    }


@app.local_entrypoint()
def main(shards: str = "0,1,2,3,4,5,6,7", num_shards: int = 8, run_tag: str = "r3_ckpt250_planner_fast_b200") -> None:
    shard_list = [int(x.strip()) for x in shards.split(",") if x.strip()]
    outs = list(run_r3_planner_fast_shard.map(shard_list, kwargs={"num_shards": num_shards, "run_tag": run_tag}))
    print("FAST PLANNER SHARDS COMPLETE:", json.dumps(outs, indent=2))
