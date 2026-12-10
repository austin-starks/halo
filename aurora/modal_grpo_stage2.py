"""
Modal 2x B200 (EP=2, 360 GB VRAM) Stage-2 Matched 2-Arm Offline GRPO Trainer for Inkling-2-Mini.

Why 2x B200 with `expert_parallel_size: 2`?
  - Our Day-1 1x B200 smoke gate proved that forwarding a 4-completion
    ~9.2K-token group on 1x B200 peaked at 176.12 / 178.36 GiB (OOM by 240 MiB).
  - At EP=2 on 2x B200 (360 GB total), MoE experts shard 2-way (~26 GiB/GPU), leaving ~100+ GiB
    free headroom per GPU with `use_chunked_grpo_logprobs: true` and `kl_beta: 0.04`.

Matched Scientific Protocol:
  - Both Arm A (`grpo_arm_a.jsonl`: code gates + raw IS backtest score) and Arm B (`grpo_arm_b.jsonl`:
    code gates + real OOS risk-adjusted backtest performance + White Circle anti-reward-hacking
    policies) initialize from the EXACT SAME merged Stage-1 bf16 anchor
    (`/mnt/halo/checkpoints/aurora-v6_1-sft-merged-bf16`), identical seed, identical group order,
    identical hyperparameters, and identical step count.

Usage (ONLY after Austin approves Stage-2 compute-spend-gate quote):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach aurora/modal_grpo_stage2.py --arm a
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach aurora/modal_grpo_stage2.py --arm b
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("aurora-halo-grpo-stage2")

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
LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


@app.function(
    image=image,
    gpu="B200:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600 + 600,  # Hard 2h10m Modal kill-switch (~$27 max per arm on 2x B200)
)
def train_stage2_grpo(
    arm: str = "b",
    merged_stage1_dir: str = "/mnt/halo/checkpoints/aurora-v6_1-sft-merged-bf16",
    dataset_path: str = "",
    num_train_epochs: float = 2.0,
    learning_rate: float = 5.0e-6,
    kl_beta: float = 0.04,
    max_runtime_hours: float = 1.9,
) -> dict:
    import yaml

    arm = arm.lower().strip()
    if arm not in ("a", "b"):
        raise ValueError(f"arm must be 'a' or 'b', got {arm!r}")

    t0 = time.time()
    os.chdir("/workspace")
    for subdir in ("stage2", "checkpoints", "configs", "logs", "tmp"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    ds_file = Path(dataset_path) if dataset_path else Path(f"/mnt/halo/stage2/grpo_arm_{arm}.jsonl")
    if not ds_file.exists():
        raise FileNotFoundError(f"Offline GRPO dataset not found on Modal Volume: {ds_file}")

    anchor = Path(merged_stage1_dir)
    if not anchor.exists():
        raise FileNotFoundError(f"Merged Stage-1 bf16 anchor not found: {anchor}")

    out_dir = Path(f"/mnt/halo/checkpoints/aurora-v6_1-grpo-arm-{arm}")
    if out_dir.exists() and not any(out_dir.glob("checkpoint-*")):
        import shutil
        shutil.rmtree(out_dir)

    cfg = {
        "model_name_or_path": str(anchor),
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "expert_parallel_size": 2,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": LORA_TARGETS,
        "dataset": [str(ds_file)],
        "test_size": 0.08,
        "advantage_method": "quantile_norm",
        "loss_type": "grpo",
        "kl_beta": kl_beta,
        "drop_degenerate_groups": True,
        "use_chunked_grpo_logprobs": True,
        "max_prompt_length": 10240,
        "max_completion_length": 1024,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "num_train_epochs": num_train_epochs,
        "output_dir": str(out_dir),
        "save_strategy": "epoch",
        "save_total_limit": 3,
        "eval_strategy": "epoch",
        "logging_steps": 2,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": 42,
    }
    cfg_path = Path("/mnt/halo/configs") / f"stage2_grpo_arm_{arm}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    volume.commit()

    max_runtime_s = max(600.0, float(max_runtime_hours) * 3600.0)
    log_path = Path("/mnt/halo/logs") / f"stage2_grpo_arm_{arm}_{int(t0)}.log"
    budget_stopped = False

    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [
                "torchrun",
                "--nproc_per_node=2",
                "scripts/training/grpo/offline.py",
                str(cfg_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        import selectors

        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        while True:
            for key, _ in sel.select(timeout=15.0):
                line = key.fileobj.readline()
                if line:
                    print(line, end="", flush=True)
                    log_fh.write(line)
                    log_fh.flush()
            if time.time() - t0 >= max_runtime_s and proc.poll() is None:
                budget_stopped = True
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30)
                break
            if proc.poll() is not None:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log_fh.write(line)
                break
        rc = proc.wait()

    volume.commit()
    wall_s = round(time.time() - t0, 1)
    summary = {
        "arm": arm,
        "returncode": rc,
        "budget_stopped": budget_stopped,
        "wall_s": wall_s,
        "est_modal_usd": round((wall_s / 3600.0) * 12.50, 2),
        "output_dir": str(out_dir),
        "log_path": str(log_path),
    }
    (Path("/mnt/halo/logs") / f"stage2_grpo_arm_{arm}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    print(f"[GRPO-ARM-{arm.upper()}-DONE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    arm: str = "b",
    num_train_epochs: float = 2.0,
    max_runtime_hours: float = 1.9,
) -> None:
    res = train_stage2_grpo.remote(
        arm=arm,
        num_train_epochs=num_train_epochs,
        max_runtime_hours=max_runtime_hours,
    )
    print(f"\n=== STAGE-2 GRPO ARM {arm.upper()} SUMMARY ===")
    print(json.dumps(res, indent=2))
    if res["returncode"] != 0 and not res["budget_stopped"]:
        raise SystemExit(res["returncode"])
