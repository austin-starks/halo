"""
Modal 1x B200 Stage-1 Multi-Turn SFT for NexusTrade Aurora V6 Executor (`thinkingmachines/Inkling-2-Mini`).

Architecture & Data (v6.1, 100% pure GOOD + counterfactuals, zero DT header):
  - Base model: `thinkingmachines/Inkling-2-Mini` (LoRA r=16, alpha=32 on text-tower attention; frozen MoE experts)
  - Train split: `train.jsonl` (10,117) + `train_counterfactuals.jsonl` (570) = 10,687 rows (from private HF repo)
  - Eval split: `val.jsonl` (1,134) + `val_counterfactuals.jsonl` (145) = 1,279 rows (zero-leak held-out split)
  - Sequence: `max_length: 12288`, `packing: true`, `train_on_completions_only: true`, `train_on_last_assistant_only: true`
  - Schedule: `2.0` epochs, cosine LR (`1.0e-4`), `grad_accum=16`, checkpoint every 100 steps (full resumable state),
    val eval every 250 steps (~0.4 epoch).
  - Overnight Budget Safety:
    * Commits Modal Volume v2 (`halo-runs`) automatically whenever a new `checkpoint-*` finishes saving.
    * Enforces a graceful `max_runtime_hours` wall-clock cap (default 8.8h ≈ $55.00 on 1x B200 at $6.25/hr) so total
      tonight spend stays strictly within $60 ($30 Starter + $30 card max) even before the $200 Halo grant lands.
    * Resuming to finish Epoch 2 (if capped) is a single command:
        MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach aurora/modal_sft_stage1.py --resume

Usage (ONLY after Austin approves compute-spend-gate quote & smoke gate passes):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach aurora/modal_sft_stage1.py
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("aurora-halo-sft-stage1-v6")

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

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"
LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
DATASET_DISK_DIR = Path("/mnt/halo/datasets/aurora_v6_1_sft_dict")
DEFAULT_OUT_DIR = Path("/mnt/halo/checkpoints/aurora-v6_1-sft-r16")


def _prepare_dataset_dict() -> Path:
    """Download v6.1 train/val splits from private HF and save as DatasetDict(train, test) on Volume v2."""
    from datasets import DatasetDict, concatenate_datasets, load_dataset
    from huggingface_hub import hf_hub_download

    marker = DATASET_DISK_DIR / "_READY_V6_1.json"
    if marker.exists():
        info = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[DATA] Reusing prepared DatasetDict on volume: {info}", flush=True)
        return DATASET_DISK_DIR

    raw_dir = Path("/mnt/halo/datasets/aurora_v6_1_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    needed = [
        "train.jsonl",
        "train_counterfactuals.jsonl",
        "val.jsonl",
        "val_counterfactuals.jsonl",
    ]
    local_files: dict[str, str] = {}
    for fname in needed:
        p = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=fname,
            local_dir=str(raw_dir),
        )
        local_files[fname] = p
        print(f"[DATA] Downloaded {fname} -> {p}", flush=True)

    def _keep_messages(ds):
        drop_cols = [c for c in ds.column_names if c != "messages"]
        return ds.remove_columns(drop_cols) if drop_cols else ds

    train_main = _keep_messages(load_dataset("json", data_files=local_files["train.jsonl"], split="train"))
    train_cf = _keep_messages(load_dataset("json", data_files=local_files["train_counterfactuals.jsonl"], split="train"))
    val_main = _keep_messages(load_dataset("json", data_files=local_files["val.jsonl"], split="train"))
    val_cf = _keep_messages(load_dataset("json", data_files=local_files["val_counterfactuals.jsonl"], split="train"))

    train_ds = concatenate_datasets([train_main, train_cf]).shuffle(seed=42)
    val_ds = concatenate_datasets([val_main, val_cf])

    assert len(train_ds) == 10687, f"Expected 10,687 train rows, got {len(train_ds)}"
    assert len(val_ds) == 1279, f"Expected 1,279 val rows, got {len(val_ds)}"

    ds_dict = DatasetDict({"train": train_ds, "test": val_ds})
    if DATASET_DISK_DIR.exists():
        import shutil
        shutil.rmtree(DATASET_DISK_DIR)
    ds_dict.save_to_disk(str(DATASET_DISK_DIR))
    meta = {
        "repo": DATASET_REPO,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "train_main": len(train_main),
        "train_cf": len(train_cf),
        "val_main": len(val_main),
        "val_cf": len(val_cf),
    }
    marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    volume.commit()
    print(f"[DATA] Prepared & committed DatasetDict: {meta}", flush=True)
    return DATASET_DISK_DIR


def _completed_checkpoints(out_dir: Path) -> set[str]:
    if not out_dir.exists():
        return set()
    found: set[str] = set()
    for p in out_dir.glob("checkpoint-*"):
        if p.is_dir() and (p / "trainer_state.json").exists():
            found.add(p.name)
    return found


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=9 * 3600 + 300,  # Hard 9h05m Modal kill-switch (~$56.77 max); inner 8.8h (~$55) stops & commits first
)
def train_stage1_sft(
    num_train_epochs: float = 2.0,
    max_runtime_hours: float = 8.8,
    learning_rate: float = 1.0e-4,
    gradient_accumulation_steps: int = 16,
    save_steps: int = 100,
    eval_steps: int = 250,
    resume: bool = True,
    run_tag: str = "aurora-v6_1-sft-r16",
) -> dict:
    import torch
    import yaml

    t0 = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "datasets", "checkpoints", "configs", "logs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[SFT] GPU={gpu_name} VRAM={total_vram_gib:.2f} GiB max_runtime_hours={max_runtime_hours}", flush=True)

    ds_dir = _prepare_dataset_dict()
    out_dir = Path("/mnt/halo/checkpoints") / run_tag
    existing_ckpts = _completed_checkpoints(out_dir)
    use_resume = bool(resume and existing_ckpts)
    if not use_resume and out_dir.exists():
        import shutil
        # Clear any stray non-checkpoint metadata from an aborted fresh start so Halo's empty-dir check passes
        shutil.rmtree(out_dir)
    print(f"[SFT] output_dir={out_dir} existing_ckpts={sorted(existing_ckpts)} resume={use_resume}", flush=True)

    cfg = {
        "model_name_or_path": MODEL_ID,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": LORA_TARGETS,
        "dataset": [str(ds_dir)],
        "conversation_field": "messages",
        "assistant_message_template": "<|message_model|>",
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "packing": True,
        "max_length": 12288,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 32,
        "num_train_epochs": num_train_epochs,
        "output_dir": str(out_dir),
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": 8,
        "save_only_model": False,
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "logging_steps": 5,
        "report_to": "none",
        "dataset_num_proc": 8,
        "seed": 42,
    }
    if use_resume:
        cfg["resume_from_checkpoint"] = True

    cfg_path = Path("/mnt/halo/configs") / f"{run_tag}_sft_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    volume.commit()

    log_path = Path("/mnt/halo/logs") / f"{run_tag}_{int(t0)}.log"
    max_runtime_s = max(600.0, float(max_runtime_hours) * 3600.0)
    seen_ckpts = set(existing_ckpts)
    budget_stopped = False

    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            ["python", "-u", "scripts/training/sft.py", str(cfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        import selectors

        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        last_check = time.time()

        while True:
            events = sel.select(timeout=15.0)
            for key, _ in events:
                line = key.fileobj.readline()
                if line:
                    print(line, end="", flush=True)
                    log_fh.write(line)
                    log_fh.flush()

            now = time.time()
            if now - last_check >= 30.0:
                last_check = now
                cur_ckpts = _completed_checkpoints(out_dir)
                new_ckpts = cur_ckpts - seen_ckpts
                if new_ckpts:
                    print(f"[SFT-VOL] New completed checkpoints {sorted(new_ckpts)} -> committing volume...", flush=True)
                    volume.commit()
                    seen_ckpts = cur_ckpts

                elapsed = now - t0
                if elapsed >= max_runtime_s and proc.poll() is None:
                    print(
                        f"[SFT-BUDGET] Reached max_runtime_hours={max_runtime_hours:.2f}h "
                        f"({elapsed/3600:.2f}h). Stopping cleanly to preserve budget cap & committing volume.",
                        flush=True,
                    )
                    budget_stopped = True
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=90)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=30)
                    break

            if proc.poll() is not None:
                # Drain any remaining lines
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log_fh.write(line)
                break

        rc = proc.wait()

    volume.commit()
    final_ckpts = sorted(_completed_checkpoints(out_dir))
    wall_s = round(time.time() - t0, 1)
    summary = {
        "run_tag": run_tag,
        "returncode": rc,
        "budget_stopped": budget_stopped,
        "wall_s": wall_s,
        "wall_hours": round(wall_s / 3600.0, 3),
        "est_modal_usd": round((wall_s / 3600.0) * 6.25, 2),
        "completed_checkpoints": final_ckpts,
        "output_dir": str(out_dir),
        "log_path": str(log_path),
    }
    (Path("/mnt/halo/logs") / f"{run_tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    print(f"[SFT-DONE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    num_train_epochs: float = 2.0,
    max_runtime_hours: float = 8.8,
    resume: bool = True,
    run_tag: str = "aurora-v6_1-sft-r16",
) -> None:
    res = train_stage1_sft.remote(
        num_train_epochs=num_train_epochs,
        max_runtime_hours=max_runtime_hours,
        resume=resume,
        run_tag=run_tag,
    )
    print("\n=== STAGE-1 SFT SUMMARY ===")
    print(json.dumps(res, indent=2))
    if res["returncode"] != 0 and not res["budget_stopped"]:
        raise SystemExit(res["returncode"])
