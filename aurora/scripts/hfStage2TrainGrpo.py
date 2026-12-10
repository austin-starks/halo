#!/usr/bin/env python3
"""
End-to-End Stage-2 Offline GRPO Launcher on Hugging Face Jobs (1x H200, free HF credits).

Steps inside the Halo hopper-1.3.0 container:
  1. Merges Stage-1 SFT LoRA (`checkpoint-700`) into `thinkingmachines/Inkling-2-Mini`
     at `/tmp/stage1_merged` so Halo's `kl_beta > 0` PEFT path anchors KL directly to
     Stage-1 SFT via live `disable_adapter()`.
  2. Runs stock Halo `scripts/training/grpo/offline.py` with `aurora_stage2_offline_grpo.yaml`.
  3. Composes Stage-1 LoRA (r=16, alpha=32) + Stage-2 GRPO LoRA (r=16, alpha=32) into a
     single mathematically exact rank-32 LoRA (`r=32, alpha=64`, ~31 MB) over stock
     `thinkingmachines/Inkling-2-Mini`:
       (W + 2 * B1 @ A1) + 2 * B2 @ A2 == W + 2 * [B1, B2] @ [A1; A2]
  4. Uploads the composed ~31 MB adapter + trainer_state.json to private HF model repo.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

import torch


def compose_exact_lora_adapters(stage1_dir: Path, stage2_dir: Path, out_dir: Path) -> None:
    """Losslessly composes two PEFT LoRA adapters on identical linear targets with matching alpha/r ratio."""
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((stage1_dir / "adapter_config.json").read_text())
    cfg2 = json.loads((stage2_dir / "adapter_config.json").read_text())
    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    assert abs(s1 - s2) < 1e-6, f"Scaling mismatch: {s1} vs {s2}"

    w1 = load_file(str(stage1_dir / "adapter_model.safetensors"))
    w2 = load_file(str(stage2_dir / "adapter_model.safetensors"))
    assert set(w1.keys()) == set(w2.keys()), "Stage-1 and Stage-2 LoRA target keys differ!"

    composed: Dict[str, torch.Tensor] = {}
    for k in sorted(w1.keys()):
        t1, t2 = w1[k], w2[k]
        if ".lora_A." in k:
            # [r, in_features] -> concat along dim=0 -> [r1 + r2, in_features]
            composed[k] = torch.cat([t1, t2], dim=0).contiguous()
        elif ".lora_B." in k:
            # [out_features, r] -> concat along dim=1 -> [out_features, r1 + r2]
            composed[k] = torch.cat([t1, t2], dim=1).contiguous()
        else:
            raise ValueError(f"Unexpected LoRA key: {k}")

    # Sanity check exact additive identity on first A/B pair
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
    print(f"[compose] Verified exact r={r1 + r2} LoRA composition (max_err={max_err:.2e})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(composed, str(out_dir / "adapter_model.safetensors"))
    new_cfg = dict(cfg2)
    new_cfg["r"] = r1 + r2
    new_cfg["lora_alpha"] = int(a1 + a2) if float(a1 + a2).is_integer() else (a1 + a2)
    new_cfg["base_model_name_or_path"] = cfg1.get("base_model_name_or_path", "thinkingmachines/Inkling-2-Mini")
    (out_dir / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--stage1-adapter-dir", type=Path, required=True)
    parser.add_argument("--grpo-config", type=Path, required=True)
    parser.add_argument("--grpo-dataset", type=Path, required=True)
    parser.add_argument("--output-hf-repo", default="austin-starks/aurora-inkling-stage2-grpo")
    parser.add_argument("--run-tag", default="round1")
    parser.add_argument("--merged-dir", type=Path, default=Path("/tmp/stage1_merged"))
    parser.add_argument("--grpo-out-dir", type=Path, default=Path("/tmp/stage2_grpo_out"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print(f"DRY RUN: would merge {args.stage1_adapter_dir} -> {args.merged_dir}, run {args.grpo_config} on {args.grpo_dataset}, upload to {args.output_hf_repo}")
        return 0

    t0 = time.perf_counter()
    import yaml
    from huggingface_hub import snapshot_download

    free_gb = shutil.disk_usage(str(args.merged_dir.parent)).free / (1024**3)
    print(f"[0/4] Disk free on {args.merged_dir.parent}: {free_gb:.1f} GiB", flush=True)

    print(f"[1/4] Merging Stage-1 SFT LoRA ({args.stage1_adapter_dir}) into {args.merged_dir}...", flush=True)
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class
    from peft import PeftModel

    # Ensure base snapshot is cached locally so we can copy trust_remote_code (*.py, *.jinja) into merged_dir
    base_snapshot_dir = Path(
        snapshot_download(
            repo_id=args.base_model,
            allow_patterns=["*.py", "*.jinja", "*.json", "tokenizer*", "special_tokens*"],
        )
    )
    cfg = resolve_build_config(args.base_model, revision=None, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(args.base_model, trust_remote_code=True, revision=None)
    base_model = auto_load_model(
        args.base_model,
        trust_remote_code=True,
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(args.stage1_adapter_dir))
    merged = peft_model.merge_and_unload()
    # Drop modelopt quantization_config so Halo loads merged bf16 cleanly
    if hasattr(merged.config, "quantization_config"):
        delattr(merged.config, "quantization_config")

    # Copy trust_remote_code *.py and *.jinja FIRST (tiny files) before potentially reclaiming 65 GB base cache
    args.merged_dir.mkdir(parents=True, exist_ok=True)
    for pat in ("*.py", "*.jinja"):
        for src in base_snapshot_dir.glob(pat):
            dst = args.merged_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
                print(f"  [remote_code] copied {src.name} -> {dst}", flush=True)

    # If local overlay disk is tight (< 80 GiB free), drop cached base safetensors now that weights live in CPU RAM
    free_before_save = shutil.disk_usage(str(args.merged_dir.parent)).free / (1024**3)
    print(f"[1/4] Disk free before save_pretrained: {free_before_save:.1f} GiB", flush=True)
    if free_before_save < 80.0:
        hf_hub_cache = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub"
        for cand in hf_hub_cache.glob("models--thinkingmachines--Inkling-2-Mini*"):
            print(f"[1/4] Reclaiming {cand} to make room for /tmp/stage1_merged...", flush=True)
            shutil.rmtree(cand, ignore_errors=True)

    merged.save_pretrained(str(args.merged_dir), safe_serialization=True)
    proc.save_pretrained(str(args.merged_dir))
    del peft_model, merged, base_model
    torch.cuda.empty_cache()
    print(f"Merged Stage-1 checkpoint saved in {time.perf_counter() - t0:.1f}s", flush=True)

    # Pre-flight chat-template check: verify Halo's render_offline_grpo_row renders Thinking effort level: 0.0
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    if "/workspace/scripts/training/grpo" not in sys.path:
        sys.path.insert(0, "/workspace/scripts/training/grpo")
    import offline as halo_offline
    from halo.model_loading.tokenizer_setup import resolve_tokenizer

    tok = resolve_tokenizer(proc)
    first_line = next(l for l in args.grpo_dataset.read_text().splitlines() if l.strip())
    sample_row = json.loads(first_line)
    rendered_row = halo_offline.render_offline_grpo_row(
        dict(sample_row), tok, tools_field=None, reasoning_effort_field="reasoning_effort"
    )
    print(
        f"[preflight] prompt head={rendered_row['prompt'][:140]!r} ... tail={rendered_row['prompt'][-80:]!r}",
        flush=True,
    )
    print(f"[preflight] comp[0] head={rendered_row['completions'][0][:120]!r}", flush=True)
    assert "Thinking effort level: 0<" in rendered_row["prompt"] or "Thinking effort level: 0.0" in rendered_row["prompt"], (
        f"CRITICAL: reasoning_effort='none' did NOT take effect! Prompt head: {rendered_row['prompt'][:200]!r}"
    )
    print("[preflight] VERIFIED: Thinking effort level: 0 matches rollout template!", flush=True)

    # Write a single resolved YAML so Halo parses list[str] dataset & overrides unambiguously
    grpo_cfg = yaml.safe_load(args.grpo_config.read_text())
    grpo_cfg["model_name_or_path"] = str(args.merged_dir)
    grpo_cfg["trust_remote_code"] = True
    grpo_cfg["dataset"] = [str(args.grpo_dataset)]
    grpo_cfg["reasoning_effort_field"] = "reasoning_effort"
    grpo_cfg["output_dir"] = str(args.grpo_out_dir)
    resolved_yaml = Path("/tmp/stage2_grpo_resolved.yaml")
    resolved_yaml.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False))

    print("[2/4] Launching Halo 1.3.0 scripts/training/grpo/offline.py...", flush=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HALO_IN_CONTAINER"] = "1"
    cmd = [
        sys.executable,
        "-u",
        "/workspace/scripts/training/grpo/offline.py",
        str(resolved_yaml),
    ]
    print("CMD:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

    # Locate final saved adapter (either grpo_out_dir root or latest checkpoint-*)
    stage2_adapter = args.grpo_out_dir
    if not (stage2_adapter / "adapter_model.safetensors").exists():
        ckpts = sorted(
            [p for p in args.grpo_out_dir.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        assert ckpts, f"No Stage-2 adapter found in {args.grpo_out_dir}"
        stage2_adapter = ckpts[-1]
    print(f"[3/4] Composing exact r=32 LoRA from {args.stage1_adapter_dir} + {stage2_adapter}...", flush=True)
    composed_dir = Path("/tmp/stage2_composed_lora")
    compose_exact_lora_adapters(args.stage1_adapter_dir, stage2_adapter, composed_dir)

    print(f"[4/4] Uploading composed adapter & trainer_state to private HF repo {args.output_hf_repo}...", flush=True)
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.output_hf_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(composed_dir),
        path_in_repo=args.run_tag,
        repo_id=args.output_hf_repo,
        repo_type="model",
        commit_message=f"Upload exact composed r=32 Stage-2 GRPO adapter ({args.run_tag})",
    )
    tstate = stage2_adapter / "trainer_state.json"
    if tstate.exists():
        api.upload_file(
            path_or_fileobj=str(tstate),
            path_in_repo=f"{args.run_tag}/trainer_state.json",
            repo_id=args.output_hf_repo,
            repo_type="model",
            commit_message=f"Upload Stage-2 GRPO trainer_state ({args.run_tag})",
        )
    print(f"ALL DONE in {time.perf_counter() - t0:.1f}s -> {args.output_hf_repo}/{args.run_tag}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
