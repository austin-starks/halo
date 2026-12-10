"""
Dedicated Modal 1x B200 Round-2 Offline GRPO Launcher (Starting From Stage-1.6 Unified 3-Role SFT).

Addresses EVERY safeguard from independent adversarial review:
  1. Hard-wired parent adapter: `austin-starks/aurora-inkling-stage16-3role-sft/stage16_3role_v1`
     (cannot accidentally train from Stage-1 or mismatch the rollout policy / KL anchor!).
  2. Dedicated NEW output repo: `austin-starks/aurora-inkling-round2-grpo` + `--run-tag round2_stage16_v1`
     (physically impossible to overwrite GRPO-R1 `aurora-inkling-stage2-grpo` or `stage16_3role_v1`!).
  3. Keeps ALL 50-step checkpoints (`save_total_limit: null`), losslessly composes EVERY checkpoint
     AND the final adapter with Stage-1.6 `r=16` into exact `r=32, alpha=64` adapters (`max_err < 1e-4`),
     and uploads them to HF so we can select the best checkpoint strictly on held-out
     `Dev-B + exec48 + planner_chrono_39` (leaving `authoring_eval_100` & `Universe-C` untouched!).
  4. Defaults to `1.0` epoch (`kl_beta=0.01`, `lr=3e-5`, `GA=16`, `max_completion_length=2048`) to avoid
     memorizing fixed off-policy rollouts in epoch 2.
  5. Supports `--dry-run` (prints exact resolved config, parent, dataset, output repo, and timeout cap
     without spinning up any GPU container).

Usage:
  # Verify resolved config locally ($0):
  python3 scripts/modalTrainRound2Grpo.py --dry-run

  # Launch on 1x Modal B200 (ONLY after Austin's explicit approval & canary pass):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --python 3.11 --with 'modal[api-proxy-support]' \
    python3 scripts/runModalCli.py run --detach scripts/modalTrainRound2Grpo.py --run-tag round2_stage16_v1
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

try:
    import modal
except ImportError:
    modal = None  # Allows local `--dry-run` without modal installed

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PARENT_ADAPTER_REPO = "austin-starks/aurora-inkling-stage16-3role-sft"
PARENT_ADAPTER_SUBDIR = "stage16_3role_v1"
DEFAULT_DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"
DEFAULT_GRPO_REMOTE = "round2_v2/grpo/round2_offline_grpo_stage16_v1.jsonl"
DEFAULT_OUTPUT_HF_REPO = "austin-starks/aurora-inkling-round2-grpo"
DEFAULT_RUN_TAG = "round2_stage16_v1"
HARD_TIMEOUT_SECS = 180 * 60  # 3.0 hours hard kill-switch ($18.75 max on 1x B200)


def _build_grpo_config(
    *,
    merged_dir: str,
    dataset_path: str,
    out_dir: str,
    num_train_epochs: float = 1.0,
    learning_rate: float = 3.0e-5,
    kl_beta: float = 0.01,
    save_steps: int = 50,
    eval_steps: int = 50,
) -> Dict[str, Any]:
    return {
        "model_name_or_path": merged_dir,
        "trust_remote_code": True,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        "dataset": [dataset_path],
        "reasoning_effort_field": "reasoning_effort",
        "test_size": 0.05,
        "dataset_num_proc": 8,
        "advantage_method": "quantile_norm",
        "best_completion_emphasis": 1.5,
        "drop_degenerate_groups": True,
        "loss_type": "dapo",
        "policy_gradient_formulation": "prob_weighted",
        "kl_beta": float(kl_beta),
        "initial_min_log_prob": -0.6,
        "min_log_prob": -3.0,
        "use_chunked_grpo_logprobs": True,
        "max_prompt_length": 9216,
        "max_completion_length": 2048,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "num_train_epochs": float(num_train_epochs),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": float(learning_rate),
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 20,
        "max_grad_norm": 0.8,
        "seed": 42,
        "output_dir": out_dir,
        "save_strategy": "steps",
        "save_steps": int(save_steps),
        "save_total_limit": None,  # Keep EVERY 50-step checkpoint for held-out selection!
        "save_only_model": True,
        "eval_strategy": "steps",
        "eval_steps": int(eval_steps),
        "eval_on_start": True,
        "generate_eval_examples": False,
        "logging_steps": 2,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "dataloader_drop_last": True,
    }


def compose_exact_lora_adapters(stage1_dir: Path, stage2_dir: Path, out_dir: Path) -> float:
    """Losslessly composes two PEFT LoRA adapters on identical targets with matching alpha/r ratio."""
    import torch
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((stage1_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((stage2_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    assert abs(s1 - s2) < 1e-6, f"Scaling mismatch: {s1} vs {s2}"

    w1 = load_file(str(stage1_dir / "adapter_model.safetensors"))
    w2 = load_file(str(stage2_dir / "adapter_model.safetensors"))
    assert set(w1.keys()) == set(w2.keys()), "Parent and GRPO LoRA target keys differ!"

    composed: Dict[str, Any] = {}
    for k in sorted(w1.keys()):
        t1, t2 = w1[k], w2[k]
        if ".lora_A." in k:
            composed[k] = torch.cat([t1, t2], dim=0).contiguous()
        elif ".lora_B." in k:
            composed[k] = torch.cat([t1, t2], dim=1).contiguous()
        else:
            raise ValueError(f"Unexpected LoRA key: {k}")

    a_keys = [k for k in composed if ".lora_A." in k]
    sample_a = a_keys[0]
    sample_b = sample_a.replace(".lora_A.", ".lora_B.")
    x = torch.randn(2, w1[sample_a].shape[1], dtype=torch.float32)
    y_sep = s1 * (x @ w1[sample_a].float().T @ w1[sample_b].float().T) + s2 * (
        x @ w2[sample_a].float().T @ w2[sample_b].float().T
    )
    s_new = (a1 + a2) / (r1 + r2)
    y_cat = s_new * (x @ composed[sample_a].float().T @ composed[sample_b].float().T)
    max_err = float((y_sep - y_cat).abs().max().item())
    assert max_err < 1e-4, f"LoRA composition verification failed: max_err={max_err}"

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(composed, str(out_dir / "adapter_model.safetensors"))
    new_cfg = dict(cfg2)
    new_cfg["r"] = r1 + r2
    new_cfg["lora_alpha"] = int(a1 + a2) if float(a1 + a2).is_integer() else (a1 + a2)
    new_cfg["base_model_name_or_path"] = BASE_MODEL
    (out_dir / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")
    return max_err


if modal is not None:
    app = modal.App("aurora-round2-stage16-grpo-train")

    # Exact same cached image as modal_sft_stage1.py & modalGenerateRound2Rollouts.py -> instant boot!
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

    @app.function(
        image=image,
        gpu="B200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=HARD_TIMEOUT_SECS,
    )
    def train_round2_grpo(
        grpo_remote_path: str = DEFAULT_GRPO_REMOTE,
        output_hf_repo: str = DEFAULT_OUTPUT_HF_REPO,
        run_tag: str = DEFAULT_RUN_TAG,
        num_train_epochs: float = 1.0,
        learning_rate: float = 3.0e-5,
        kl_beta: float = 0.01,
        save_steps: int = 50,
        eval_steps: int = 50,
    ) -> Dict[str, Any]:
        # Must be set BEFORE importing huggingface_hub
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")
        if "/workspace/scripts/training/grpo" not in sys.path:
            sys.path.insert(0, "/workspace/scripts/training/grpo")

        import torch
        import yaml
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
        from peft import PeftModel

        assert output_hf_repo != "austin-starks/aurora-inkling-stage2-grpo", (
            "SAFETY BLOCK: refusing to overwrite Round-1 GRPO repo!"
        )
        assert output_hf_repo != PARENT_ADAPTER_REPO, (
            "SAFETY BLOCK: refusing to overwrite Stage-1.6 SFT parent repo!"
        )

        t0 = time.perf_counter()
        for sub in ("hf", "hf/datasets", "tmp", "merged", "grpo", "checkpoints"):
            (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

        # 1. Fetch Stage-1.6 parent adapter & verified Round-2 GRPO dataset
        parent_root = Path(
            snapshot_download(
                repo_id=PARENT_ADAPTER_REPO,
                repo_type="model",
                allow_patterns=[f"{PARENT_ADAPTER_SUBDIR}/*"],
                local_dir="/tmp/parent_stage16_adapter",
            )
        )
        parent_dir = parent_root / PARENT_ADAPTER_SUBDIR
        assert (parent_dir / "adapter_model.safetensors").exists(), f"Missing parent adapter: {parent_dir}"
        pcfg = json.loads((parent_dir / "adapter_config.json").read_text(encoding="utf-8"))
        assert int(pcfg["r"]) == 16 and int(pcfg["lora_alpha"]) == 32, f"Unexpected parent LoRA cfg: {pcfg}"

        grpo_local = Path(
            hf_hub_download(
                repo_id=DEFAULT_DATASET_REPO,
                repo_type="dataset",
                filename=grpo_remote_path,
                local_dir="/mnt/halo/grpo",
            )
        )
        n_groups = sum(1 for l in grpo_local.read_text(encoding="utf-8").splitlines() if l.strip())
        print(
            f"[1/5] Parent={PARENT_ADAPTER_REPO}/{PARENT_ADAPTER_SUBDIR} (r=16,a=32) | "
            f"GRPO dataset={grpo_remote_path} ({n_groups} groups) -> {output_hf_repo}/{run_tag}",
            flush=True,
        )

        # 2. Merge Stage-1.6 r=16 LoRA into pinned Inkling-2-Mini on Volume v2 (KL reference anchor!)
        merged_dir = Path(f"/mnt/halo/merged/{PARENT_ADAPTER_SUBDIR}_{PINNED_REV[:8]}")
        ready_marker = merged_dir / "_MERGED_OK.json"
        from halo.model_loading.model_preparation import (
            apply_family_patches,
            auto_load_model,
            resolve_build_config,
        )
        from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer

        proc = load_processing_class(BASE_MODEL, trust_remote_code=True, revision=PINNED_REV)
        if ready_marker.exists() and (merged_dir / "config.json").exists():
            print(f"[2/5] Reusing cached merged Stage-1.6 base at {merged_dir}", flush=True)
        else:
            t_m = time.perf_counter()
            print(f"[2/5] Merging {PARENT_ADAPTER_SUBDIR} into {BASE_MODEL}@{PINNED_REV[:8]} -> {merged_dir}...", flush=True)
            base_snap = Path(
                snapshot_download(
                    repo_id=BASE_MODEL,
                    revision=PINNED_REV,
                    allow_patterns=["*.py", "*.jinja", "*.json", "tokenizer*", "special_tokens*"],
                )
            )
            cfg = resolve_build_config(BASE_MODEL, revision=PINNED_REV, trust_remote_code=True)
            apply_family_patches(cfg, None)
            base_model = auto_load_model(
                BASE_MODEL,
                revision=PINNED_REV,
                trust_remote_code=True,
                config=cfg,
                dtype=torch.bfloat16,
                device_map="cuda",
            )
            peft_model = PeftModel.from_pretrained(base_model, str(parent_dir))
            merged = peft_model.merge_and_unload()
            if hasattr(merged.config, "quantization_config"):
                delattr(merged.config, "quantization_config")
            merged_dir.mkdir(parents=True, exist_ok=True)
            for pat in ("*.py", "*.jinja"):
                for src in base_snap.glob(pat):
                    dst = merged_dir / src.name
                    if not dst.exists():
                        shutil.copy2(src, dst)
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            proc.save_pretrained(str(merged_dir))
            del peft_model, merged, base_model
            torch.cuda.empty_cache()
            ready_marker.write_text(
                json.dumps({"parent": f"{PARENT_ADAPTER_REPO}/{PARENT_ADAPTER_SUBDIR}", "rev": PINNED_REV}),
                encoding="utf-8",
            )
            volume.commit()
            print(f"[2/5] Merged & committed Stage-1.6 base in {time.perf_counter()-t_m:.1f}s", flush=True)

        # 3. Hard preflight check on Halo's exact render_offline_grpo_row
        import offline as halo_offline

        tok = resolve_tokenizer(proc)
        first_line = next(l for l in grpo_local.read_text(encoding="utf-8").splitlines() if l.strip())
        sample_row = json.loads(first_line)
        assert isinstance(sample_row["completions"], list) and isinstance(sample_row["completions"][0], list), (
            "CRITICAL: completions must be List[List[dict]] for Halo 1.3.0!"
        )
        rendered_row = halo_offline.render_offline_grpo_row(
            dict(sample_row), tok, tools_field=None, reasoning_effort_field="reasoning_effort"
        )
        assert "Thinking effort level: 0<" in rendered_row["prompt"] or "Thinking effort level: 0.0" in rendered_row["prompt"], (
            f"CRITICAL: reasoning_effort='none' did NOT render! Head: {rendered_row['prompt'][:200]!r}"
        )
        assert "Thinking effort level: 0.9" not in rendered_row["prompt"], "CRITICAL: 0.9 leaked!"
        print("[preflight] VERIFIED: Thinking effort level: 0 + List[List[dict]] schema!", flush=True)

        # 4. Run Halo 1.3.0 OfflineGRPOTrainer (keeping ALL 50-step checkpoints!)
        grpo_out_dir = Path(f"/mnt/halo/checkpoints/{run_tag}")
        if grpo_out_dir.exists():
            shutil.rmtree(grpo_out_dir)
        grpo_out_dir.mkdir(parents=True, exist_ok=True)

        grpo_cfg = _build_grpo_config(
            merged_dir=str(merged_dir),
            dataset_path=str(grpo_local),
            out_dir=str(grpo_out_dir),
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            kl_beta=kl_beta,
            save_steps=save_steps,
            eval_steps=eval_steps,
        )
        resolved_yaml = Path(f"/tmp/{run_tag}_grpo_resolved.yaml")
        resolved_yaml.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")

        print(f"[3/5] Launching Halo 1.3.0 scripts/training/grpo/offline.py ({num_train_epochs} ep, lr={learning_rate}, kl={kl_beta})...", flush=True)
        env = dict(os.environ)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["HALO_IN_CONTAINER"] = "1"
        subprocess.run(
            [sys.executable, "-u", "/workspace/scripts/training/grpo/offline.py", str(resolved_yaml)],
            check=True,
            env=env,
        )
        volume.commit()

        # 5. Losslessly compose EVERY 50-step checkpoint + final adapter into r=32, alpha=64 & upload to HF!
        ckpts = sorted(
            [p for p in grpo_out_dir.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        final_src = grpo_out_dir if (grpo_out_dir / "adapter_model.safetensors").exists() else (ckpts[-1] if ckpts else None)
        assert final_src is not None, f"No GRPO adapter saved in {grpo_out_dir}!"

        api = HfApi()
        api.create_repo(repo_id=output_hf_repo, repo_type="model", private=True, exist_ok=True)

        uploaded_tags: List[str] = []
        # Upload intermediate 50-step composed r=32 checkpoints
        for ck in ckpts:
            comp_dir = Path(f"/tmp/composed_{ck.name}")
            err = compose_exact_lora_adapters(parent_dir, ck, comp_dir)
            if (ck / "trainer_state.json").exists():
                shutil.copy2(ck / "trainer_state.json", comp_dir / "trainer_state.json")
            sub_tag = f"{run_tag}/{ck.name}"
            api.upload_folder(
                folder_path=str(comp_dir),
                path_in_repo=sub_tag,
                repo_id=output_hf_repo,
                repo_type="model",
                commit_message=f"Upload composed r=32 checkpoint {sub_tag} (max_err={err:.2e})",
            )
            uploaded_tags.append(sub_tag)
            print(f"[4/5] Uploaded {output_hf_repo}/{sub_tag} (max_err={err:.2e})", flush=True)

        # Upload final composed r=32 adapter at <run_tag>/final
        final_comp = Path("/tmp/composed_final")
        final_err = compose_exact_lora_adapters(parent_dir, final_src, final_comp)
        for ts_cand in (grpo_out_dir / "trainer_state.json", *(reversed([c / "trainer_state.json" for c in ckpts]))):
            if ts_cand.exists():
                shutil.copy2(ts_cand, final_comp / "trainer_state.json")
                break
        final_tag = f"{run_tag}/final"
        api.upload_folder(
            folder_path=str(final_comp),
            path_in_repo=final_tag,
            repo_id=output_hf_repo,
            repo_type="model",
            commit_message=f"Upload final Round-2 GRPO composed r=32 adapter ({final_tag}, max_err={final_err:.2e})",
        )
        uploaded_tags.append(final_tag)

        tot_s = time.perf_counter() - t0
        summary = {
            "parent": f"{PARENT_ADAPTER_REPO}/{PARENT_ADAPTER_SUBDIR}",
            "dataset": grpo_remote_path,
            "n_groups": n_groups,
            "output_hf_repo": output_hf_repo,
            "uploaded_adapters": uploaded_tags,
            "final_compose_max_err": final_err,
            "total_secs": round(tot_s, 1),
            "est_usd_b200": round((tot_s / 3600.0) * 6.25, 2),
        }
        print(f"[5/5] ROUND-2 GRPO COMPLETE: {json.dumps(summary, indent=2)}", flush=True)
        return summary

    @app.local_entrypoint()
    def main(
        grpo_remote_path: str = DEFAULT_GRPO_REMOTE,
        output_hf_repo: str = DEFAULT_OUTPUT_HF_REPO,
        run_tag: str = DEFAULT_RUN_TAG,
        num_train_epochs: float = 1.0,
        learning_rate: float = 3.0e-5,
        kl_beta: float = 0.01,
        save_steps: int = 50,
        eval_steps: int = 50,
        dry_run: bool = False,
    ) -> None:
        cfg = _build_grpo_config(
            merged_dir=f"/mnt/halo/merged/{PARENT_ADAPTER_SUBDIR}_{PINNED_REV[:8]}",
            dataset_path=f"/mnt/halo/grpo/{grpo_remote_path}",
            out_dir=f"/mnt/halo/checkpoints/{run_tag}",
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            kl_beta=kl_beta,
            save_steps=save_steps,
            eval_steps=eval_steps,
        )
        preview = {
            "dry_run": dry_run,
            "gpu": "1x Modal B200",
            "hard_timeout_mins": HARD_TIMEOUT_SECS // 60,
            "hard_cap_usd": round((HARD_TIMEOUT_SECS / 3600.0) * 6.25, 2),
            "base_model": f"{BASE_MODEL}@{PINNED_REV}",
            "parent_adapter": f"{PARENT_ADAPTER_REPO}/{PARENT_ADAPTER_SUBDIR}",
            "dataset_repo": DEFAULT_DATASET_REPO,
            "grpo_remote_path": grpo_remote_path,
            "output_hf_repo": output_hf_repo,
            "run_tag": run_tag,
            "resolved_grpo_cfg": cfg,
        }
        print(json.dumps(preview, indent=2))
        if dry_run:
            print("DRY RUN ONLY — zero GPU containers launched.")
            return
        res = train_round2_grpo.remote(
            grpo_remote_path=grpo_remote_path,
            output_hf_repo=output_hf_repo,
            run_tag=run_tag,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            kl_beta=kl_beta,
            save_steps=save_steps,
            eval_steps=eval_steps,
        )
        print("TRAINING RESULT:", json.dumps(res, indent=2))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--grpo-remote-path", default=DEFAULT_GRPO_REMOTE)
    p.add_argument("--output-hf-repo", default=DEFAULT_OUTPUT_HF_REPO)
    p.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    p.add_argument("--num-train-epochs", type=float, default=1.0)
    a = p.parse_args()
    assert a.dry_run, "Run via modal CLI (scripts/runModalCli.py run ...) for real GPU execution; local CLI supports --dry-run only."
    cfg = _build_grpo_config(
        merged_dir=f"/mnt/halo/merged/{PARENT_ADAPTER_SUBDIR}_{PINNED_REV[:8]}",
        dataset_path=f"/mnt/halo/grpo/{a.grpo_remote_path}",
        out_dir=f"/mnt/halo/checkpoints/{a.run_tag}",
        num_train_epochs=a.num_train_epochs,
    )
    print(
        json.dumps(
            {
                "dry_run": True,
                "gpu": "1x Modal B200",
                "hard_timeout_mins": HARD_TIMEOUT_SECS // 60,
                "hard_cap_usd": round((HARD_TIMEOUT_SECS / 3600.0) * 6.25, 2),
                "base_model": f"{BASE_MODEL}@{PINNED_REV}",
                "parent_adapter": f"{PARENT_ADAPTER_REPO}/{PARENT_ADAPTER_SUBDIR}",
                "dataset_repo": DEFAULT_DATASET_REPO,
                "grpo_remote_path": a.grpo_remote_path,
                "output_hf_repo": a.output_hf_repo,
                "run_tag": a.run_tag,
                "resolved_grpo_cfg": cfg,
            },
            indent=2,
        )
    )
