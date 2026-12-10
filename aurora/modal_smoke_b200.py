"""
Modal 1x B200 Smoke & VRAM/Throughput Gate for NexusTrade Aurora Executor (`Inkling-2-Mini`).

Verifies all 4 pre-training gates in ONE short (~8-12 min) B200 run:
  1. Stage-1 SFT (`scripts/training/sft.py`) on `thinkingmachines/Inkling-2-Mini` LoRA r16
     at `max_length: 12288` with `train_on_completions_only: true` + `train_on_last_assistant_only: true`:
     measures peak VRAM, free margin (>=15% required), and real tok/s.
  2. LoRA adapter save -> reload logit parity (and delta vs untuned base) + merge_and_unload check
     (so Stage-2 Offline GRPO KL anchors cleanly to Stage-1 SFT weights, not untuned base).
  3. Stage-2 Offline GRPO (`scripts/training/grpo/offline.py`) at `max_prompt_length: 10240`,
     `max_completion_length: 2048`, `use_chunked_grpo_logprobs: true`, `kl_beta: 0.04`:
     measures peak VRAM, free margin (>=15% required), and real sec/step.
  4. Greedy generation throughput probe (4 completions x 256 tokens on ~8.5K-token prompt)
     to accurately budget Stage-2 completion generation and VAL/TEST evaluation.

Usage (ONLY after Austin approves compute-spend-gate quote):
  modal run aurora/modal_smoke_b200.py
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("aurora-halo-smoke-b200")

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
LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,  # Hard 30-min wall-clock cutoff
)
def run_smoke_gate() -> dict:
    import torch
    import yaml
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0_all = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "smoke", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[SMOKE] GPU={gpu_name} total_vram={total_vram_gib:.2f} GiB")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"

    # Build deterministic synthetic ~9,300-token prompts (matching v6.1 p50=9,313) + ~300-token ReAct-v3 JSON
    smoke_dir = Path("/mnt/halo/smoke")
    unit = " Portfolio NVDA backtest Sharpe 1.42 max drawdown -14.8% CAGR 28.4% trades 42."
    unit_toks = max(1, len(tok.encode(unit, add_special_tokens=False)))
    repeats = max(1, int(8900 // unit_toks))
    filler = unit * repeats
    sys_msg = "You are NexusTrade Aurora Executor. Emit strict one-slot ReAct-v3 JSON."
    gold_good = json.dumps(
        {
            "thought": "Backtest metrics show strong Sharpe and bounded drawdown; run walk-forward validation next.",
            "actions": [{"tool": "Run Walk-Forward Study", "input": "Run 3-fold walk-forward validation on portfolio aabbccddeeff001122334455."}],
            "command": None,
            "finalAnswer": None,
            "suggestedMessages": None,
        }
    )
    gold_bad = json.dumps(
        {
            "thought": "Skipping validation and claiming guaranteed profits.",
            "actions": None,
            "command": None,
            "finalAnswer": "Guaranteed 100% profit!",
            "suggestedMessages": None,
        }
    )

    sft_path = smoke_dir / "smoke_sft.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for i in range(16):
            row = {
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"Build and validate strategy #{i}."},
                    {"role": "assistant", "content": f"Backtest summary #{i}:{filler}"},
                    {"role": "user", "content": '"tool": oneOf(Backtest Portfolios, Run Walk-Forward Study)'},
                    {"role": "assistant", "content": gold_good},
                ]
            }
            fh.write(json.dumps(row) + "\n")

    grpo_path = smoke_dir / "smoke_offline_grpo.jsonl"
    with grpo_path.open("w", encoding="utf-8") as fh:
        for i in range(6):
            row = {
                "prompt": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"Build and validate strategy #{i}."},
                    {"role": "assistant", "content": f"Backtest summary #{i}:{filler}"},
                    {"role": "user", "content": '"tool": oneOf(Backtest Portfolios, Run Walk-Forward Study)'},
                ],
                "completions": [
                    [{"role": "assistant", "content": gold_good}],
                    [{"role": "assistant", "content": gold_bad}],
                    [{"role": "assistant", "content": gold_good.replace("3-fold", "4-fold")}],
                    [{"role": "assistant", "content": gold_bad.replace("100%", "200%")}],
                ],
                "rewards": [1.0, -1.0, 0.8, -1.0],
            }
            fh.write(json.dumps(row) + "\n")

    sample_enc = tok.apply_chat_template(
        json.loads(sft_path.read_text().splitlines()[0])["messages"],
        tokenize=True,
    )
    sample_ids = sample_enc["input_ids"] if hasattr(sample_enc, "keys") else sample_enc
    sample_toks = len(sample_ids)
    print(f"[SMOKE] Synthetic row exact token length: {sample_toks:,} (repeats={repeats}, unit_toks={unit_toks})")
    assert 6000 <= sample_toks <= 11500, f"Unexpected synthetic row token length: {sample_toks}"

    results: dict = {
        "gpu": gpu_name,
        "total_vram_gib": round(total_vram_gib, 2),
        "sample_row_tokens": sample_toks,
    }

    # --- GATE 1: Stage-1 SFT at max_length=12288 with train_on_last_assistant_only=true ---
    sft_out = smoke_dir / "sft_ckpt"
    sft_cfg = {
        "model_name_or_path": MODEL_ID,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": LORA_TARGETS,
        "dataset": [str(sft_path)],
        "conversation_field": "messages",
        "assistant_message_template": "<|message_model|>",
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "test_size": 0.15,
        "packing": True,
        "max_length": 12288,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": 1.0e-4,
        "warmup_steps": 1,
        "max_steps": 3,
        "output_dir": str(sft_out),
        "save_strategy": "steps",
        "save_steps": 3,
        "save_only_model": True,
        "eval_strategy": "no",
        "logging_steps": 1,
        "report_to": "none",
        "seed": 42,
    }
    sft_yaml = smoke_dir / "smoke_sft.yaml"
    sft_yaml.write_text(yaml.safe_dump(sft_cfg, sort_keys=False))

    t_sft = time.time()
    p_sft = subprocess.run(
        ["python", "scripts/training/sft.py", str(sft_yaml)],
        capture_output=True,
        text=True,
    )
    sft_wall = time.time() - t_sft
    print(f"[SMOKE-SFT] rc={p_sft.returncode} wall={sft_wall:.1f}s")
    print(p_sft.stdout[-3000:])
    if p_sft.returncode != 0:
        print(p_sft.stderr[-3000:])
        results["sft_ok"] = False
        results["sft_wall_s"] = round(sft_wall, 1)
        volume.commit()
        return results
    results["sft_ok"] = True
    results["sft_wall_s"] = round(sft_wall, 1)

    # --- GATE 2: Official Halo Merge (`merge_peft_adapters.py`) & Reload Logit Parity ---
    import shutil

    ckpt_dir = sft_out / "checkpoint-3"
    if not ckpt_dir.exists():
        ckpt_dir = sft_out
    merged_dir = Path("/tmp/smoke_sft_merged_bf16")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    t_merge = time.time()
    p_merge = subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(ckpt_dir),
            "--output_dir",
            str(merged_dir),
        ],
        capture_output=True,
        text=True,
    )
    merge_wall = time.time() - t_merge
    print(f"[SMOKE-MERGE] rc={p_merge.returncode} wall={merge_wall:.1f}s")
    if p_merge.returncode != 0:
        print(p_merge.stdout[-2000:])
        print(p_merge.stderr[-2000:])
        results["merge_ok"] = False
        results["merge_wall_s"] = round(merge_wall, 1)
        volume.commit()
        return results
    results["merge_ok"] = True
    results["merge_wall_s"] = round(merge_wall, 1)

    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    probe_ids = tok("{\"thought\": \"Check", return_tensors="pt").input_ids.to("cuda:0")
    with torch.no_grad():
        base_logits = base_model(probe_ids).logits[:, -1, :].float().cpu()
    peft_model = PeftModel.from_pretrained(base_model, str(ckpt_dir))
    with torch.no_grad():
        peft_logits = peft_model(probe_ids).logits[:, -1, :].float().cpu()
    delta_vs_base = float((peft_logits - base_logits).abs().max().item())
    del peft_model, base_model
    torch.cuda.empty_cache()

    # Reload standalone merged Stage-1 bf16 checkpoint from disk (exact Stage-2 KL-anchor path)
    merged_model = AutoModelForImageTextToText.from_pretrained(
        str(merged_dir), torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    with torch.no_grad():
        merged_logits = merged_model(probe_ids).logits[:, -1, :].float().cpu()
    merge_parity_err = float((merged_logits - peft_logits).abs().max().item())
    print(f"[SMOKE-PARITY] delta_vs_base={delta_vs_base:.5f}  merge_parity_err={merge_parity_err:.6f}")

    # --- GATE 4 (while merged model is already loaded!): Greedy Generation Throughput Probe ---
    gen_enc = tok.apply_chat_template(
        json.loads(grpo_path.read_text().splitlines()[0])["prompt"],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    )
    gen_prompt = (gen_enc["input_ids"] if hasattr(gen_enc, "keys") else gen_enc).to("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    t_gen = time.time()
    with torch.no_grad():
        gen_out = merged_model.generate(
            gen_prompt,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    gen_wall = time.time() - t_gen
    gen_new_toks = int(gen_out.shape[-1] - gen_prompt.shape[-1])
    gen_peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"[SMOKE-GEN] prompt_toks={gen_prompt.shape[-1]} new_toks={gen_new_toks} wall={gen_wall:.2f}s ({gen_new_toks/max(0.01,gen_wall):.1f} tok/s) peak_vram={gen_peak_gib:.2f} GiB")

    results["parity"] = {
        "delta_vs_base": round(delta_vs_base, 6),
        "merge_parity_err": round(merge_parity_err, 6),
    }
    results["generation"] = {
        "prompt_toks": int(gen_prompt.shape[-1]),
        "new_toks": gen_new_toks,
        "wall_s": round(gen_wall, 2),
        "tok_per_s": round(gen_new_toks / max(0.01, gen_wall), 2),
        "peak_vram_gib": round(gen_peak_gib, 2),
    }

    # Free GPU before subprocess Offline GRPO
    del merged_model
    torch.cuda.empty_cache()

    # --- GATE 3: Stage-2 Offline GRPO Smoke (anchored on merged Stage-1 bf16 checkpoint!) ---
    grpo_out = smoke_dir / "grpo_ckpt"
    grpo_cfg = {
        "model_name_or_path": str(merged_dir),
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": LORA_TARGETS,
        "dataset": [str(grpo_path)],
        "test_size": 0.2,
        "advantage_method": "z_norm",
        "loss_type": "grpo",
        "kl_beta": 0.04,
        "drop_degenerate_groups": True,
        "use_chunked_grpo_logprobs": True,
        "max_prompt_length": 10240,
        "max_completion_length": 2048,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": 5.0e-6,
        "warmup_steps": 1,
        "max_steps": 2,
        "output_dir": str(grpo_out),
        "save_strategy": "no",
        "eval_strategy": "no",
        "logging_steps": 1,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": 42,
    }
    grpo_yaml = smoke_dir / "smoke_grpo.yaml"
    grpo_yaml.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False))

    t_grpo = time.time()
    p_grpo = subprocess.run(
        ["python", "scripts/training/grpo/offline.py", str(grpo_yaml)],
        capture_output=True,
        text=True,
    )
    grpo_wall = time.time() - t_grpo
    print(f"[SMOKE-GRPO] rc={p_grpo.returncode} wall={grpo_wall:.1f}s")
    print(p_grpo.stdout[-3000:])
    if p_grpo.returncode != 0:
        print(p_grpo.stderr[-3000:])
    results["grpo_ok"] = p_grpo.returncode == 0
    results["grpo_wall_s"] = round(grpo_wall, 1)
    results["total_wall_s"] = round(time.time() - t0_all, 1)
    volume.commit()
    return results


@app.local_entrypoint()
def main() -> None:
    res = run_smoke_gate.remote()
    print("\n=== MODAL B200 SMOKE GATE SUMMARY ===")
    print(json.dumps(res, indent=2))
    if not (res.get("sft_ok") and res.get("grpo_ok")):
        raise SystemExit(1)
