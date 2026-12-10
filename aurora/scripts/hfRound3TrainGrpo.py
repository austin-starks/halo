#!/usr/bin/env python3
"""
End-to-End Round-3 Iterative On-Policy K=16 Offline GRPO Launcher on Hugging Face Jobs (1x H200, free HF credits).

Steps inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:
  1. Merges Round-2 `checkpoint-250` (`r=32, alpha=64`) into pinned `thinkingmachines/Inkling-2-Mini@fcd43a42...`
     at `/tmp/r3_ckpt250_merged` so Halo's `kl_beta=0.015` anchors KL directly to `ckpt-250`.
  2. Verifies Halo `render_offline_grpo_row` preflight (`Thinking effort level: 0`).
  3. Runs stock Halo 1.3.0 `scripts/training/grpo/offline.py` with `aurora_round3_offline_grpo_hf.yaml`.
  4. Losslessly composes `ckpt-250` (`r=32, alpha=64`) + EVERY 50-step & final Round-3 delta (`r=16, alpha=32`)
     into single exact `r=48, alpha=96` PEFT adapters (`max_err < 1e-4`, ~46 MB each) + `trainer_state.json`
     and uploads to private HF `austin-starks/aurora-inkling-round3-grpo/round3_3role_v1/`.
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
from typing import Dict, List

import torch

PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PROTECTED_REPOS = {
    "austin-starks/aurora-inkling-stage1-sft",
    "austin-starks/aurora-inkling-stage2-grpo",
    "austin-starks/aurora-inkling-stage15-rft-sft",
    "austin-starks/aurora-inkling-stage16-3role-sft",
    "austin-starks/aurora-inkling-round2-grpo",
}


def compose_exact_lora_adapters(parent_dir: Path, delta_dir: Path, out_dir: Path) -> float:
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((parent_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((delta_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    assert abs(s1 - s2) < 1e-6, f"Scaling mismatch: {s1} vs {s2}"

    w1 = load_file(str(parent_dir / "adapter_model.safetensors"))
    w2 = load_file(str(delta_dir / "adapter_model.safetensors"))
    assert set(w1.keys()) == set(w2.keys()), "Parent and delta LoRA target keys differ!"

    composed: Dict[str, torch.Tensor] = {}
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
    print(f"[compose] Verified exact r={r1 + r2}, alpha={int(a1 + a2)} composition (max_err={max_err:.2e})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(composed, str(out_dir / "adapter_model.safetensors"))
    new_cfg = dict(cfg2)
    new_cfg["r"] = r1 + r2
    new_cfg["lora_alpha"] = int(a1 + a2) if float(a1 + a2).is_integer() else (a1 + a2)
    new_cfg["base_model_name_or_path"] = cfg1.get("base_model_name_or_path", "thinkingmachines/Inkling-2-Mini")
    (out_dir / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")
    return max_err


def main() -> int:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--parent-adapter-dir", type=Path, required=True)
    parser.add_argument("--grpo-config", type=Path, required=True)
    parser.add_argument("--grpo-dataset", type=Path, required=True)
    parser.add_argument("--output-hf-repo", default="austin-starks/aurora-inkling-round3-grpo")
    parser.add_argument("--run-tag", default="round3_3role_v1")
    parser.add_argument("--merged-dir", type=Path, default=Path("/tmp/r3_ckpt250_merged"))
    parser.add_argument("--grpo-out-dir", type=Path, default=Path("/tmp/round3_grpo_out"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    assert args.output_hf_repo not in PROTECTED_REPOS, f"SAFETY BLOCK: refusing to overwrite {args.output_hf_repo}!"
    if args.dry_run:
        print(f"DRY RUN OK: parent={args.parent_adapter_dir} -> {args.output_hf_repo}/{args.run_tag}")
        return 0

    t0 = time.perf_counter()
    import yaml
    from huggingface_hub import HfApi, snapshot_download

    free_gb = shutil.disk_usage(str(args.merged_dir.parent)).free / (1024**3)
    print(f"[0/4] Disk free on {args.merged_dir.parent}: {free_gb:.1f} GiB", flush=True)

    print(f"[1/4] Merging parent LoRA ({args.parent_adapter_dir}) into {args.base_model}@{PINNED_REV[:8]}...", flush=True)
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
    from peft import PeftModel

    base_snapshot_dir = Path(
        snapshot_download(
            repo_id=args.base_model,
            revision=PINNED_REV,
            allow_patterns=["*.py", "*.jinja", "*.json", "tokenizer*", "special_tokens*"],
        )
    )
    cfg = resolve_build_config(args.base_model, revision=PINNED_REV, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(args.base_model, trust_remote_code=True, revision=PINNED_REV)
    base_model = auto_load_model(
        args.base_model,
        revision=PINNED_REV,
        trust_remote_code=True,
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(args.parent_adapter_dir))
    merged = peft_model.merge_and_unload()
    if hasattr(merged.config, "quantization_config"):
        delattr(merged.config, "quantization_config")

    args.merged_dir.mkdir(parents=True, exist_ok=True)
    for pat in ("*.py", "*.jinja"):
        for src in base_snapshot_dir.glob(pat):
            dst = args.merged_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)

    free_before_save = shutil.disk_usage(str(args.merged_dir.parent)).free / (1024**3)
    print(f"[1/4] Disk free before save_pretrained: {free_before_save:.1f} GiB", flush=True)
    if free_before_save < 80.0:
        hf_hub_cache = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub"
        for cand in hf_hub_cache.glob("models--thinkingmachines--Inkling-2-Mini*"):
            shutil.rmtree(cand, ignore_errors=True)

    merged.save_pretrained(str(args.merged_dir), safe_serialization=True)
    proc.save_pretrained(str(args.merged_dir))
    del peft_model, merged, base_model
    torch.cuda.empty_cache()
    print(f"[1/4] Merged parent saved in {time.perf_counter() - t0:.1f}s", flush=True)

    for p in ("/workspace", "/workspace/scripts/training/grpo"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import offline as halo_offline

    tok = resolve_tokenizer(proc)
    first_line = next(l for l in args.grpo_dataset.read_text(encoding="utf-8").splitlines() if l.strip())
    sample_row = json.loads(first_line)
    rendered_row = halo_offline.render_offline_grpo_row(
        dict(sample_row), tok, tools_field=None, reasoning_effort_field="reasoning_effort"
    )
    assert "Thinking effort level: 0<" in rendered_row["prompt"] or "Thinking effort level: 0.0" in rendered_row["prompt"], (
        f"CRITICAL: reasoning_effort='none' did NOT render! Head: {rendered_row['prompt'][:200]!r}"
    )
    print("[preflight] VERIFIED: Thinking effort level: 0 matches rollout template!", flush=True)

    grpo_cfg = yaml.safe_load(args.grpo_config.read_text(encoding="utf-8"))
    grpo_cfg["model_name_or_path"] = str(args.merged_dir)
    grpo_cfg["trust_remote_code"] = True
    grpo_cfg["dataset"] = [str(args.grpo_dataset)]
    grpo_cfg["reasoning_effort_field"] = "reasoning_effort"
    grpo_cfg["output_dir"] = str(args.grpo_out_dir)
    resolved_yaml = Path("/tmp/round3_grpo_resolved.yaml")
    resolved_yaml.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")

    print("[2/4] Launching Halo 1.3.0 scripts/training/grpo/offline.py...", flush=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HALO_IN_CONTAINER"] = "1"
    subprocess.run(
        [sys.executable, "-u", "/workspace/scripts/training/grpo/offline.py", str(resolved_yaml)],
        check=True,
        env=env,
    )

    ckpts = sorted(
        [p for p in args.grpo_out_dir.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    final_src = args.grpo_out_dir if (args.grpo_out_dir / "adapter_model.safetensors").exists() else (ckpts[-1] if ckpts else None)
    assert final_src is not None, f"No Round-3 adapter saved in {args.grpo_out_dir}"

    api = HfApi()
    api.create_repo(repo_id=args.output_hf_repo, repo_type="model", private=True, exist_ok=True)
    uploaded: List[str] = []

    for ck in ckpts:
        comp_dir = Path(f"/tmp/r3_composed_{ck.name}")
        err = compose_exact_lora_adapters(args.parent_adapter_dir, ck, comp_dir)
        if (ck / "trainer_state.json").exists():
            shutil.copy2(ck / "trainer_state.json", comp_dir / "trainer_state.json")
        sub = f"{args.run_tag}/{ck.name}"
        api.upload_folder(
            folder_path=str(comp_dir),
            path_in_repo=sub,
            repo_id=args.output_hf_repo,
            repo_type="model",
            commit_message=f"Upload composed r=48 checkpoint {sub} (max_err={err:.2e})",
        )
        uploaded.append(sub)
        print(f"[3/4] Uploaded {args.output_hf_repo}/{sub}", flush=True)

    final_comp = Path("/tmp/r3_composed_final")
    final_err = compose_exact_lora_adapters(args.parent_adapter_dir, final_src, final_comp)
    for ts_cand in (args.grpo_out_dir / "trainer_state.json", *(reversed([c / "trainer_state.json" for c in ckpts]))):
        if ts_cand.exists():
            shutil.copy2(ts_cand, final_comp / "trainer_state.json")
            break
    final_sub = f"{args.run_tag}/final"
    api.upload_folder(
        folder_path=str(final_comp),
        path_in_repo=final_sub,
        repo_id=args.output_hf_repo,
        repo_type="model",
        commit_message=f"Upload final Round-3 composed r=48 adapter ({final_sub}, max_err={final_err:.2e})",
    )
    uploaded.append(final_sub)
    print(f"[4/4] ROUND-3 HF GRPO COMPLETE in {time.perf_counter() - t0:.1f}s -> {uploaded}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
