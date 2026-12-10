"""
Modal 1x B200 Stage-2 Candidate Rollout Generator for NexusTrade Aurora (`Inkling-2-Mini`).

1. Merges the selected Stage-1 SFT LoRA checkpoint into a standalone bf16 KL-anchor model on
   Modal Volume v2 (`/mnt/halo/checkpoints/aurora-v6_1-sft-merged-bf16`) via Halo's official
   `scripts/after_training/merge_peft_adapters.py` (reuses if already merged).
2. Loads `stage2_prompts.jsonl` from Volume v2 (or downloads from private HF repo) and generates
   `K=4` diverse candidate completions per prompt (`temperature=0.85`, `top_p=0.95`, deterministic
   per-candidate seeds `[101, 102, 103, 104]`).
3. Saves incrementally every 25 prompts + calls `volume.commit()` so interrupted runs resume with
   zero wasted GPU minutes.

Usage (ONLY after Stage-1 SFT checkpoint is selected & Austin approves spend quote):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach aurora/modal_stage2_generate.py \
    --sft-ckpt /mnt/halo/checkpoints/aurora-v6_1-sft-r16/checkpoint-600 \
    --num-candidates 4 --max-runtime-hours 3.5
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("aurora-halo-stage2-generate")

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
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"


def _ensure_merged_stage1(sft_ckpt: Path, merged_dir: Path) -> Path:
    marker = merged_dir / "_MERGED_FROM.json"
    if marker.exists():
        info = json.loads(marker.read_text(encoding="utf-8"))
        if info.get("sft_ckpt") == str(sft_ckpt):
            print(f"[MERGE] Reusing merged Stage-1 bf16 anchor at {merged_dir}", flush=True)
            return merged_dir

    print(f"[MERGE] Merging Stage-1 adapter {sft_ckpt} -> {merged_dir}", flush=True)
    t0 = time.time()
    p = subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(sft_ckpt),
            "--output_dir",
            str(merged_dir),
        ],
        capture_output=True,
        text=True,
    )
    print(f"[MERGE] rc={p.returncode} wall={time.time() - t0:.1f}s", flush=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], flush=True)
        print(p.stderr[-2000:], flush=True)
        raise RuntimeError(f"merge_peft_adapters.py failed with rc={p.returncode}")
    marker.write_text(json.dumps({"sft_ckpt": str(sft_ckpt), "merged_at": time.time()}, indent=2), encoding="utf-8")
    volume.commit()
    return merged_dir


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600 + 600,
)
def generate_stage2_candidates(
    sft_ckpt: str,
    prompts_path: str = "/mnt/halo/stage2/stage2_prompts.jsonl",
    out_path: str = "/mnt/halo/stage2/candidates.jsonl",
    merged_dir: str = "/mnt/halo/checkpoints/aurora-v6_1-sft-merged-bf16",
    num_candidates: int = 4,
    prompt_batch_size: int = 2,
    max_new_tokens: int = 768,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_runtime_hours: float = 3.5,
) -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    os.chdir("/workspace")
    for subdir in ("hf", "tmp", "checkpoints", "stage2"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    merged = _ensure_merged_stage1(Path(sft_ckpt), Path(merged_dir))

    p_path = Path(prompts_path)
    if not p_path.exists():
        dl = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename="stage2/stage2_prompts.jsonl",
            local_dir="/mnt/halo/stage2_hf",
        )
        p_path = Path(dl)

    prompts = [json.loads(line) for line in p_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_file.exists():
        with out_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done_ids.add(str(json.loads(line)["rowId"]))
    remaining = [r for r in prompts if str(r["rowId"]) not in done_ids]
    print(
        f"[GEN] Loaded {len(prompts)} prompts; resuming with {len(done_ids)} complete, "
        f"{len(remaining)} remaining (prompt_batch_size={prompt_batch_size}, K={num_candidates} -> "
        f"{prompt_batch_size * num_candidates} parallel seqs)",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(str(merged), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    tok.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        str(merged),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()

    max_runtime_s = max(600.0, float(max_runtime_hours) * 3600.0)
    written_this_run = 0
    budget_stopped = False

    with out_file.open("a", encoding="utf-8") as out_fh:
        for b_start in range(0, len(remaining), max(1, prompt_batch_size)):
            if time.time() - t0 >= max_runtime_s:
                print(f"[GEN-BUDGET] Reached max_runtime_hours={max_runtime_hours:.2f}h; stopping cleanly.", flush=True)
                budget_stopped = True
                break

            batch_recs = remaining[b_start : b_start + max(1, prompt_batch_size)]
            rendered_texts = [
                tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False)
                for r in batch_recs
            ]
            enc = tok(rendered_texts, return_tensors="pt", padding=True).to("cuda:0")
            padded_in_len = int(enc["input_ids"].shape[-1])

            torch.manual_seed(101 + b_start)
            t_b = time.time()
            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=num_candidates,
                    pad_token_id=tok.pad_token_id,
                )
            batch_wall = round(time.time() - t_b, 2)

            for i, rec in enumerate(batch_recs):
                rid = str(rec["rowId"])
                completions: list[list[dict[str, str]]] = []
                gen_meta: list[dict] = []
                for k in range(num_candidates):
                    seq_idx = i * num_candidates + k
                    new_ids = out_ids[seq_idx, padded_in_len:]
                    text = tok.decode(new_ids, skip_special_tokens=True).strip()
                    completions.append([{"role": "assistant", "content": text}])
                    gen_meta.append({
                        "k": k,
                        "new_tokens": int((new_ids != tok.pad_token_id).sum().item()),
                        "batch_wall_s": batch_wall,
                    })

                out_row = {
                    "rowId": rid,
                    "bucket": rec.get("bucket", ""),
                    "workflowClass": rec.get("workflowClass", ""),
                    "goldKind": rec.get("goldKind", ""),
                    "goldTools": rec.get("goldTools", []),
                    "runQuality": rec.get("runQuality", ""),
                    "allowlist": rec.get("allowlist", []),
                    "idsInPrefix": rec.get("idsInPrefix", []),
                    "counterfactualType": rec.get("counterfactualType", ""),
                    "isBacktestableStrategyTurn": bool(rec.get("isBacktestableStrategyTurn", False)),
                    "prompt": rec["prompt"],
                    "referenceAssistant": rec.get("referenceAssistant", ""),
                    "completions": completions,
                    "generationMeta": gen_meta,
                }
                out_fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                done_ids.add(rid)
                written_this_run += 1
            out_fh.flush()

            if written_this_run % 10 < len(batch_recs) or b_start == 0:
                avg_s = (time.time() - t0) / max(1, written_this_run)
                peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"[GEN] progress={len(done_ids)}/{len(prompts)} (+{written_this_run} this run, "
                    f"{avg_s:.1f}s/prompt, batch_wall={batch_wall}s, peak_vram={peak_gib:.1f} GiB)",
                    flush=True,
                )
            if written_this_run % 24 < len(batch_recs):
                volume.commit()

    volume.commit()
    wall_s = round(time.time() - t0, 1)
    summary = {
        "total_prompts": len(prompts),
        "completed_prompts": len(done_ids),
        "written_this_run": written_this_run,
        "num_candidates": num_candidates,
        "budget_stopped": budget_stopped,
        "merged_dir": str(merged),
        "out_path": str(out_file),
        "wall_s": wall_s,
        "est_modal_usd": round((wall_s / 3600.0) * 6.25, 2),
    }
    print(f"[GEN-DONE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    sft_ckpt: str = "/mnt/halo/checkpoints/aurora-v6_1-sft-r16/checkpoint-600",
    num_candidates: int = 4,
    prompt_batch_size: int = 2,
    max_runtime_hours: float = 3.5,
) -> None:
    res = generate_stage2_candidates.remote(
        sft_ckpt=sft_ckpt,
        num_candidates=num_candidates,
        prompt_batch_size=prompt_batch_size,
        max_runtime_hours=max_runtime_hours,
    )
    print("\n=== STAGE-2 GENERATION SUMMARY ===")
    print(json.dumps(res, indent=2))
