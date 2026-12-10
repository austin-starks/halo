"""
Modal 1x B200 Round-2 K=8 Rollout Generator from Stage-1.6 Unified 3-Role SFT (`stage16_3role_v1`).

Reuses the EXACT cached `halo:blackwell-1.3.0` image & Volume v2 (`halo-runs`, with Inkling-2-Mini cached
in `/mnt/halo/hf`) from Stage-1 SFT for instant boot and zero image rebuilds.

Usage (Canary Shard 0/8 ONLY):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach scripts/modalGenerateRound2Rollouts.py --shard-idx 0 --num-shards 8

Fan-out Shards 1..7 (ONLY after Austin approves post-canary handoff):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach scripts/modalGenerateRound2Rollouts.py --shards 1,2,3,4,5,6,7 --num-shards 8
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

app = modal.App("aurora-round2-stage16-k8-rollouts")

# Exact same image definition as modal_sft_stage1.py -> 100% Modal image cache hit!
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
PROMPTS_REMOTE = "round2_v2/prompts/round2_train_prompts_v2.jsonl"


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
        msgs = list(row["messages"])
        if msgs and msgs[-1].get("role") == "assistant":
            msgs = msgs[:-1]
        return msgs
    return [{"role": "user", "content": row["prompt"]}]


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=75 * 60,  # Hard 75m Modal kill-switch ($7.81 max on 1x B200; measured 8x7.16m + 3m exec = ~60m)
)
def run_rollout_shard(
    shard_idx: int = 0,
    num_shards: int = 8,
    num_generations: int = 8,
    exec_generations: int = 4,
    batch_size: int = 60,
    exec_batch_size: int = 4,
    max_new_tokens: int = 2048,
    exec_max_new_tokens: int = 1536,
    max_input_tokens: int = 9216,
    run_tag: str = "r2_stage16_k8_b200",
    seed: int = 2026120316,
    resume_existing: bool = True,
) -> Dict[str, Any]:
    # Must set BEFORE importing huggingface_hub to avoid xet upload failures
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

    # 1. Fetch verified Round-2 prompts & Stage-1.6 3-Role adapter
    prompts_local = Path(
        hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=PROMPTS_REMOTE,
            local_dir="/tmp/r2_prompts",
        )
    )
    adapter_root = Path(
        snapshot_download(
            repo_id=ADAPTER_REPO,
            repo_type="model",
            allow_patterns=[f"{ADAPTER_SUBDIR}/*"],
            local_dir="/tmp/stage16_adapter",
        )
    )
    adapter_dir = adapter_root / ADAPTER_SUBDIR
    assert (adapter_dir / "adapter_model.safetensors").exists(), f"Missing adapter in {adapter_dir}"

    all_rows = [json.loads(l) for l in prompts_local.read_text(encoding="utf-8").splitlines() if l.strip()]
    shard_rows = [r for i, r in enumerate(all_rows) if i % num_shards == shard_idx]
    n_r3 = sum(1 for r in shard_rows if r["task_type"] != "executor_guard")
    n_r2 = sum(1 for r in shard_rows if r["task_type"] == "executor_guard")
    print(
        f"[1/3] Modal B200 Shard {shard_idx}/{num_shards}: {len(shard_rows)}/{len(all_rows)} prompts "
        f"(Role3={n_r3} x K={num_generations}, Role2={n_r2} x K={exec_generations}) | run_tag={run_tag}",
        flush=True,
    )

    # 2. Load pinned Inkling-2-Mini + merge Stage-1.6 r=16 LoRA for fast decoding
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
    load_s = time.perf_counter() - t0
    print(f"[2/3] Loaded & merged {ADAPTER_REPO}/{ADAPTER_SUBDIR} on B200 in {load_s:.1f}s", flush=True)

    stop_ids: List[int] = []
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    if not stop_ids and tokenizer.eos_token_id is not None:
        stop_ids = [int(tokenizer.eos_token_id)]

    temperatures = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.00]
    exec_temps = [0.70, 0.80, 0.90, 1.00]

    jobs: List[Dict[str, Any]] = []
    results: Dict[str, List[str]] = {}
    for r in shard_rows:
        is_exec = r["task_type"] == "executor_guard"
        k = exec_generations if is_exec else num_generations
        t_list = exec_temps if is_exec else temperatures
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
            jobs.append(
                {
                    "prompt_id": r["prompt_id"],
                    "task_type": r["task_type"],
                    "gen_idx": g,
                    "temp": t_list[g % len(t_list)],
                    "text": rendered,
                    "len": len(rendered),
                }
            )

    short_jobs = [j for j in jobs if j["task_type"] != "executor_guard"]
    long_jobs = [j for j in jobs if j["task_type"] == "executor_guard"]

    api = HfApi()
    out_dir = Path("/mnt/halo/rollouts") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard_{shard_idx}_of_{num_shards}.jsonl"
    repo_dst = f"round2_v2/rollouts/{run_tag}/shard_{shard_idx}_of_{num_shards}.jsonl"

    # Resume any already-completed generations from Modal volume or HF checkpoint (saves ~$3+ on Shard 0!)
    n_resumed = 0
    if resume_existing:
        existing_src: Optional[Path] = None
        if out_path.exists():
            existing_src = out_path
        else:
            try:
                dl = hf_hub_download(
                    repo_id=DATASET_REPO,
                    repo_type="dataset",
                    filename=repo_dst,
                    local_dir="/tmp/r2_resume",
                )
                existing_src = Path(dl)
            except Exception:
                existing_src = None
        if existing_src is not None and existing_src.exists():
            for line in existing_src.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = rec.get("prompt_id")
                comps = rec.get("completions") or []
                if pid in results:
                    for gi, val in enumerate(comps):
                        if gi < len(results[pid]) and isinstance(val, str) and val.strip():
                            results[pid][gi] = val
                            n_resumed += 1
            if n_resumed > 0:
                print(f"  [resume] Loaded {n_resumed} existing completions from {existing_src}", flush=True)

    # Filter jobs down to only missing slots
    short_jobs = [j for j in short_jobs if not results[j["prompt_id"]][j["gen_idx"]].strip()]
    long_jobs = [j for j in long_jobs if not results[j["prompt_id"]][j["gen_idx"]].strip()]
    print(f"  [plan] Remaining jobs after resume: role3={len(short_jobs)}, role2={len(long_jobs)}", flush=True)

    def _upload(tag: str, fatal: bool = False) -> None:
        with out_path.open("w", encoding="utf-8") as f:
            for r in shard_rows:
                f.write(
                    json.dumps(
                        {
                            "prompt_id": r["prompt_id"],
                            "task_type": r["task_type"],
                            "completions": results.get(r["prompt_id"], []),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        volume.commit()
        last_exc: Optional[Exception] = None
        for attempt in range(1, 5):
            try:
                api.upload_file(
                    path_or_fileobj=str(out_path),
                    path_in_repo=repo_dst,
                    repo_id=DATASET_REPO,
                    repo_type="dataset",
                )
                print(f"  [checkpointed {tag}] -> {DATASET_REPO}/{repo_dst}", flush=True)
                return
            except Exception as exc:
                last_exc = exc
                print(f"  [upload retry {attempt}/4 on {tag}] {exc}", flush=True)
                time.sleep(3.0 * attempt)
        if fatal and last_exc is not None:
            raise last_exc
        print(f"  [WARN] intermediate upload failed on {tag}: {last_exc}", flush=True)

    torch.manual_seed(seed + shard_idx)
    torch.cuda.manual_seed_all(seed + shard_idx)

    @torch.inference_mode()
    def _try_generate_once(chunk: List[Dict[str, Any]], t_val: float, max_in: int, max_new: int) -> bool:
        texts = [c["text"] for c in chunk]
        enc = input_ids = attention_mask = gen = None
        oom = False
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
            in_len = int(input_ids.shape[1])
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=t_val,
                top_p=0.95,
                pad_token_id=int(tokenizer.pad_token_id),
                eos_token_id=stop_ids,
                use_cache=True,
            )
            out_len = int(gen.shape[1] - in_len)
            for pos, item in enumerate(chunk):
                raw_txt = tokenizer.decode(gen[pos, in_len:], skip_special_tokens=False)
                results[item["prompt_id"]][item["gen_idx"]] = _extract_inkling_visible_text(raw_txt)
            print(f"    ok bs={len(chunk)} in={in_len} out={out_len}", flush=True)
        except torch.OutOfMemoryError:
            oom = True
        finally:
            del enc, input_ids, attention_mask, gen
            gc.collect()
            torch.cuda.empty_cache()
        return not oom

    def _run_chunk_safe(chunk: List[Dict[str, Any]], t_val: float, max_in: int, max_new: int, label: str) -> None:
        if _try_generate_once(chunk, t_val, max_in, max_new):
            return
        if len(chunk) <= 1:
            raise RuntimeError(f"OOM even at bs=1 for {chunk[0]['prompt_id']}")
        mid = len(chunk) // 2
        print(f"  [oom halve] {label} (T={t_val:.2f}): {len(chunk)} -> {mid}+{len(chunk)-mid}", flush=True)
        _run_chunk_safe(chunk[:mid], t_val, max_in, max_new, label)
        _run_chunk_safe(chunk[mid:], t_val, max_in, max_new, label)

    def _run_bucket(bucket: List[Dict[str, Any]], bs: int, max_in: int, max_new: int, label: str) -> None:
        by_gen: Dict[int, List[Dict[str, Any]]] = {}
        for j in bucket:
            by_gen.setdefault(j["gen_idx"], []).append(j)
        done = 0
        tb = time.perf_counter()
        for g_idx in sorted(by_gen.keys()):
            g_jobs = sorted(by_gen[g_idx], key=lambda x: x["len"])
            t_val = g_jobs[0]["temp"]
            tg = time.perf_counter()
            for start in range(0, len(g_jobs), bs):
                chunk = g_jobs[start : start + bs]
                _run_chunk_safe(chunk, t_val, max_in, max_new, label)
                done += len(chunk)
            print(
                f"  [{label} g={g_idx} T={t_val:.2f}] {done}/{len(bucket)} "
                f"(wave={time.perf_counter()-tg:.1f}s, total={time.perf_counter()-tb:.1f}s)",
                flush=True,
            )
            _upload(f"{label}_g{g_idx}_T{t_val:.2f}")

    # Run Role-2 Executor guards FIRST (~2.5 min) so 100% of all 40x4 guards are guaranteed saved!
    if long_jobs:
        _run_bucket(long_jobs, exec_batch_size, max_input_tokens, exec_max_new_tokens, "role2_executor_guard")
    if short_jobs:
        _run_bucket(short_jobs, batch_size, 3072, max_new_tokens, "role3_trading_const")

    _upload("FINAL", fatal=True)
    tot_s = time.perf_counter() - t0
    n_nonempty = sum(1 for vs in results.values() for v in vs if v.strip())
    n_expected = sum(len(vs) for vs in results.values())
    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "run_tag": run_tag,
        "prompts": len(shard_rows),
        "completions_nonempty": n_nonempty,
        "completions_expected": n_expected,
        "load_secs": round(load_s, 1),
        "total_secs": round(tot_s, 1),
        "est_usd_b200": round((tot_s / 3600.0) * 6.25, 2),
        "repo_dst": f"{DATASET_REPO}/{repo_dst}",
    }
    print(f"[3/3] SHARD COMPLETE: {json.dumps(summary)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    shard_idx: int = 0,
    shards: str = "",
    num_shards: int = 8,
    run_tag: str = "r2_stage16_k8_b200",
    batch_size: int = 60,
    exec_batch_size: int = 4,
) -> None:
    if shards.strip():
        idx_list = [int(x.strip()) for x in shards.split(",") if x.strip()]
        print(f"Spawning {len(idx_list)} parallel Modal B200 rollout shards: {idx_list} (of {num_shards})...")
        results = list(
            run_rollout_shard.starmap(
                [(i, num_shards, 8, 4, batch_size, exec_batch_size, 2048, 1536, 9216, run_tag) for i in idx_list]
            )
        )
        print("ALL SHARDS COMPLETE:", json.dumps(results, indent=2))
    else:
        print(f"Running single Modal B200 canary shard {shard_idx}/{num_shards} (run_tag={run_tag})...")
        res = run_rollout_shard.remote(
            shard_idx=shard_idx,
            num_shards=num_shards,
            batch_size=batch_size,
            exec_batch_size=exec_batch_size,
            run_tag=run_tag,
        )
        print("CANARY COMPLETE:", json.dumps(res, indent=2))
