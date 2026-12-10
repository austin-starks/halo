#!/usr/bin/env python3
"""
Round-3 On-Policy Role-3 K=16 Strategy Rollouts on 8x Modal B200 from `round2_3role_v1/checkpoint-250`.
240 Universe-A prompts (30/shard) x K=16 = 3,840 completions with broad T=0.70..1.08 exploration ladder.
Hard 75m timeout cap per shard ($62.50 max across 8x B200; est. ~$42.50).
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
PROMPTS_REMOTE = "round3_v1/prompts/round3_role3_prompts_240.jsonl"

TEMP_LADDER_K16 = [
    0.70, 0.72, 0.75, 0.78,
    0.80, 0.82, 0.85, 0.88,
    0.90, 0.92, 0.95, 0.98,
    1.00, 1.02, 1.05, 1.08,
]

app = modal.App("aurora-round3-role3-k16-rollouts")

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
    timeout=75 * 60,  # Hard 75m kill-switch ($7.81/shard max = $62.50 max across 8 shards)
)
def run_role3_k16_shard(
    shard_idx: int = 0,
    num_shards: int = 8,
    num_generations: int = 16,
    batch_size: int = 30,
    max_new_tokens: int = 2048,
    max_input_tokens: int = 3072,
    run_tag: str = "r3_ckpt250_k16_b200",
    seed: int = 2026120401,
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
        hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename=PROMPTS_REMOTE, local_dir="/tmp/r3_prompts")
    )
    all_rows = [json.loads(l) for l in prompts_local.read_text(encoding="utf-8").splitlines() if l.strip()]
    shard_rows = [r for i, r in enumerate(all_rows) if i % num_shards == shard_idx]
    print(f"[1/3] Role-3 K={num_generations} Shard {shard_idx}/{num_shards}: {len(shard_rows)} prompts (bs={batch_size})", flush=True)

    adapter_root = Path(
        snapshot_download(
            repo_id=ADAPTER_REPO,
            repo_type="model",
            allow_patterns=[f"{ADAPTER_SUBDIR}/*"],
            local_dir="/tmp/ckpt250_adapter",
        )
    )
    adapter_dir = adapter_root / ADAPTER_SUBDIR
    assert (adapter_dir / "adapter_model.safetensors").exists(), f"Missing adapter: {adapter_dir}"

    cfg = resolve_build_config(BASE_MODEL, revision=PINNED_REV, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(BASE_MODEL, trust_remote_code=True, revision=PINNED_REV)
    tokenizer = resolve_tokenizer(proc)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = auto_load_model(
        BASE_MODEL,
        revision=PINNED_REV,
        config=cfg,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model = model.merge_and_unload()
    model.eval()
    print(f"[2/3] Merged {ADAPTER_REPO}/{ADAPTER_SUBDIR} on B200 in {time.perf_counter()-t0:.1f}s", flush=True)

    stop_ids: List[int] = []
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if not stop_ids and tokenizer.eos_token_id is not None:
        stop_ids = [int(tokenizer.eos_token_id)]

    # Render once & sort by prompt length to minimize left-padding waste
    rendered: List[tuple[int, Dict[str, Any], str]] = []
    for r in shard_rows:
        txt = tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        if not txt.endswith("<|content_text|>"):
            txt = txt + "<|message_model|><|content_text|>"
        rendered.append((len(txt), r, txt))
    rendered.sort(key=lambda x: x[0])

    results: Dict[str, List[str]] = {r["prompt_id"]: [""] * num_generations for r in shard_rows}
    out_local = Path(f"/mnt/halo/rollouts/{run_tag}_shard_{shard_idx}_of_{num_shards}.jsonl")
    repo_dst = f"round3_v1/rollouts/{run_tag}/shard_{shard_idx}_of_{num_shards}.jsonl"
    api = HfApi()

    def _save_and_upload(tag: str) -> None:
        with out_local.open("w", encoding="utf-8") as f:
            for r in shard_rows:
                pid = r["prompt_id"]
                f.write(
                    json.dumps(
                        {
                            "prompt_id": pid,
                            "task_type": r.get("task_type"),
                            "store_kind": r.get("store_kind"),
                            "completions": results[pid],
                        },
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
                print(f"  [checkpointed {tag}] -> {DATASET_REPO}/{repo_dst}", flush=True)
                return
            except Exception as e:
                print(f"  [warn upload {attempt+1}/4] {e}", flush=True)
                time.sleep(2.0 * (attempt + 1))

    t_gen = time.perf_counter()
    done_cnt = 0
    for g in range(num_generations):
        temp = TEMP_LADDER_K16[g % len(TEMP_LADDER_K16)]
        t_wave = time.perf_counter()
        torch.manual_seed(seed + shard_idx * 1009 + g * 97)
        torch.cuda.manual_seed_all(seed + shard_idx * 1009 + g * 97)
        i = 0
        cur_bs = batch_size
        while i < len(rendered):
            chunk = rendered[i : i + cur_bs]
            chunk_t = [x[2] for x in chunk]
            chunk_r = [x[1] for x in chunk]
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
                        max_new_tokens=max_new_tokens,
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
            f"  [role3 g={g}/{num_generations-1} T={temp:.2f}] {done_cnt}/{len(shard_rows)*num_generations} "
            f"(wave={time.perf_counter()-t_wave:.1f}s, total={time.perf_counter()-t_gen:.1f}s)",
            flush=True,
        )
        _save_and_upload(f"g{g}_T{temp:.2f}")

    _save_and_upload("FINAL")
    tot = time.perf_counter() - t0
    nonempty = sum(sum(1 for c in v if c.strip()) for v in results.values())
    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "prompts": len(shard_rows),
        "completions_nonempty": nonempty,
        "completions_expected": len(shard_rows) * num_generations,
        "total_secs": round(tot, 1),
        "est_usd_b200": round((tot / 3600.0) * 6.25, 2),
        "repo_dst": f"{DATASET_REPO}/{repo_dst}",
    }
    print(f"[3/3] SHARD COMPLETE: {json.dumps(summary)}", flush=True)
    return summary


@app.local_entrypoint()
def main(shards: str = "0,1,2,3,4,5,6,7", num_shards: int = 8, num_generations: int = 16, run_tag: str = "r3_ckpt250_k16_b200") -> None:
    shard_list = [int(x.strip()) for x in shards.split(",") if x.strip()]
    print(f"Spawning {len(shard_list)} parallel Modal B200 Role-3 K={num_generations} shards: {shard_list}...", flush=True)
    outs = list(
        run_role3_k16_shard.map(
            shard_list,
            kwargs={"num_shards": num_shards, "num_generations": num_generations, "run_tag": run_tag},
        )
    )
    print("\n=== ALL ROLE-3 K=16 SHARDS COMPLETE ===")
    print(json.dumps(outs, indent=2))
