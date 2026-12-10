#!/usr/bin/env python3
"""
Track A Round 4 — Halo 1.3.0 Offline GRPO on Modal 1x H200 (Starting from `round3_3role_v1/checkpoint-200`, r=48 -> r=64).

Safeguards:
  1. Hard-wired parent adapter: `austin-starks/aurora-inkling-round3-grpo/round3_3role_v1/checkpoint-200` (r=48, alpha=96).
  2. Protected repos list: physically refuses to write to stage1/stage2/stage15/stage16/round2/round3 repos.
  3. Dedicated NEW output repo: `austin-starks/aurora-inkling-round4-grpo` (`round4_3role_v1/`).
  4. Merges `R3 ckpt-200` cleanly into BF16 (without SGLang F32 mutations) so Halo's `kl_beta=0.015` anchors directly to R3.
  5. Verifies `Thinking effort level: 0` via `halo_offline.render_offline_grpo_row` BEFORE training step 1.
  6. Losslessly composes EVERY 50-step checkpoint + final delta (`r=16, alpha=32`) with `R3 ckpt-200` (`r=48, alpha=96`)
     into a single exact `r=64, alpha=128` PEFT adapter (`max_err < 1e-4`) and uploads to HF + `halo-runs`.
  7. Hard container timeout (`3.5h`) + soft training deadline (`3.1h`) leaving 24m uncontested for composition & upload.

Dry-run ($0):
  AURORA_DRY_RUN=1 python3 aurora/scripts/modalRound4TrainGrpo.py
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "halo-competition")))
R4_GRPO_LOCAL = ROOT / "data/round4/round4_3role_grpo_v1.jsonl"
YAML_LOCAL = Path(__file__).resolve().parent / "aurora_round4_offline_grpo.yaml"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PARENT_REPO = "austin-starks/aurora-inkling-round3-grpo"
PARENT_SUBDIR = "round3_3role_v1/checkpoint-200"
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"
DATASET_REMOTE = "round4_v1/grpo/round4_3role_grpo_v1.jsonl"
OUTPUT_HF_REPO = "austin-starks/aurora-inkling-round4-grpo"
RUN_TAG = "round4_3role_v1"

PROTECTED_REPOS = {
    "austin-starks/aurora-inkling-stage1-sft",
    "austin-starks/aurora-inkling-stage2-grpo",
    "austin-starks/aurora-inkling-stage15-rft-sft",
    "austin-starks/aurora-inkling-stage16-3role-sft",
    "austin-starks/aurora-inkling-round2-grpo",
    "austin-starks/aurora-inkling-round3-grpo",
}

HALO_IMG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 96, 2)  # $6.13/hr
HARD_TIMEOUT_SECS = int(os.environ.get("R4_GRPO_TIMEOUT_MIN", "190")) * 60  # 3.17h = $19.41 hard cap (< $20)
SOFT_DEADLINE_SECS = max(1800, HARD_TIMEOUT_SECS - 1200)  # Leave 20m for final compose + HF upload
DRY_RUN = os.environ.get("AURORA_DRY_RUN", "0") == "1"


def _preflight() -> Dict[str, Any]:
    assert OUTPUT_HF_REPO not in PROTECTED_REPOS
    assert YAML_LOCAL.is_file(), f"Missing YAML: {YAML_LOCAL}"
    n_groups = 0
    n_comps = 0
    if R4_GRPO_LOCAL.is_file():
        for ln in R4_GRPO_LOCAL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                n_groups += 1
                n_comps += len(obj.get("completions") or [])
    est_steps = int(round((n_comps * 0.95) / 16)) if n_comps else 0
    est_hours = round(max(0.5, (n_comps / 4131.0) * 1.96 + 0.12), 2) if n_comps else 2.2
    return {
        "mode": "DRY_RUN_NO_GPU" if DRY_RUN else "LIVE_MODAL_R4_GRPO",
        "parentAdapter": f"{PARENT_REPO}/{PARENT_SUBDIR}",
        "outputHfRepo": f"{OUTPUT_HF_REPO}/{RUN_TAG}",
        "datasetReady": R4_GRPO_LOCAL.is_file(),
        "groups": n_groups,
        "completions": n_comps,
        "estSteps": est_steps,
        "gpu": "H200:1 + 8 CPU + 96 GiB",
        "hourlyUsd": HOURLY_USD,
        "estHours": est_hours,
        "estTotalUsd": round(est_hours * HOURLY_USD, 2),
        "hardTimeoutMin": HARD_TIMEOUT_SECS // 60,
        "hardCeilingUsd": round((HARD_TIMEOUT_SECS / 3600.0) * HOURLY_USD, 2),
    }


if DRY_RUN:
    print(json.dumps(_preflight(), indent=2))
    raise SystemExit(0)

import modal

app = modal.App("aurora-tracka-round4-offline-grpo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

if modal.is_local():
    info = _preflight()
    assert info["datasetReady"], f"Missing scored dataset: {R4_GRPO_LOCAL}"
    image = (
        modal.Image.from_registry(HALO_IMG)
        .entrypoint([])
        .env(
            {
                "HF_HUB_DISABLE_XET": "1",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
        .add_local_file(str(YAML_LOCAL), "/tmp/aurora_round4_offline_grpo.yaml")
        .add_local_file(str(R4_GRPO_LOCAL), "/tmp/round4_3role_grpo_v1.jsonl")
    )
else:
    image = modal.Image.from_registry(HALO_IMG).entrypoint([])


def compose_exact_lora_adapters(parent_dir: Path, delta_dir: Path, out_dir: Path) -> float:
    import torch
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((parent_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((delta_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    assert abs(s1 - s2) < 1e-6, f"Scaling mismatch: {s1} vs {s2}"

    w1 = load_file(str(parent_dir / "adapter_model.safetensors"))
    w2 = load_file(str(delta_dir / "adapter_model.safetensors"))
    assert set(w1.keys()) == set(w2.keys()), "Parent and delta LoRA keys differ!"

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
    sa = a_keys[0]
    sb = sa.replace(".lora_A.", ".lora_B.")
    x = torch.randn(2, w1[sa].shape[1], dtype=torch.float32)
    y_sep = s1 * (x @ w1[sa].float().T @ w1[sb].float().T) + s2 * (x @ w2[sa].float().T @ w2[sb].float().T)
    s_new = (a1 + a2) / (r1 + r2)
    y_cat = s_new * (x @ composed[sa].float().T @ composed[sb].float().T)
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


@app.function(
    image=image,
    gpu="H200:1",
    cpu=8,
    memory=96 * 1024,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=HARD_TIMEOUT_SECS,
)
def train_r4_grpo(
    learning_rate: float = 1.5e-5,
    kl_beta: float = 0.015,
    num_train_epochs: float = 1.0,
    save_steps: int = 50,
) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    for p in ("/workspace", "/workspace/scripts/training/grpo"):
        if p not in sys.path:
            sys.path.insert(0, p)

    import selectors
    import torch
    import yaml
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
    from huggingface_hub import HfApi, snapshot_download
    from peft import PeftModel
    import offline as halo_offline

    api = HfApi()
    api.create_repo(repo_id=OUTPUT_HF_REPO, repo_type="model", private=True, exist_ok=True)

    print(f"[1/4] Downloading parent adapter {PARENT_REPO}/{PARENT_SUBDIR}...", flush=True)
    parent_root = Path(
        snapshot_download(
            repo_id=PARENT_REPO,
            repo_type="model",
            allow_patterns=[f"{PARENT_SUBDIR}/*"],
            local_dir="/tmp/r3_parent_adapter",
        )
    )
    parent_dir = parent_root / PARENT_SUBDIR
    assert (parent_dir / "adapter_model.safetensors").exists()

    merged_dir = Path("/tmp/r4_ckpt200_merged")
    print(f"[1/4] Merging R3 ckpt-200 (r=48) into {BASE_MODEL}@{PINNED_REV[:8]} -> {merged_dir}...", flush=True)
    base_snapshot_dir = Path(
        snapshot_download(
            repo_id=BASE_MODEL,
            revision=PINNED_REV,
            allow_patterns=["*.py", "*.jinja", "*.json", "tokenizer*", "special_tokens*"],
        )
    )
    cfg = resolve_build_config(BASE_MODEL, revision=PINNED_REV, trust_remote_code=True)
    apply_family_patches(cfg, None)
    proc = load_processing_class(BASE_MODEL, trust_remote_code=True, revision=PINNED_REV)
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

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    for pat in ("*.py", "*.jinja"):
        for src in base_snapshot_dir.glob(pat):
            shutil.copy2(src, merged_dir / src.name)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    proc.save_pretrained(str(merged_dir))
    del peft_model, merged, base_model
    torch.cuda.empty_cache()
    print(f"[1/4] Merged parent saved in {time.time() - t0:.1f}s", flush=True)

    # 2/4 Preflight render verification
    tok = resolve_tokenizer(proc)
    first_line = next(l for l in Path("/tmp/round4_3role_grpo_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    rendered = halo_offline.render_offline_grpo_row(
        dict(json.loads(first_line)), tok, tools_field=None, reasoning_effort_field="reasoning_effort"
    )
    assert "Thinking effort level: 0<" in rendered["prompt"] or "Thinking effort level: 0.0" in rendered["prompt"], (
        f"CRITICAL: reasoning_effort='none' did NOT render! Head: {rendered['prompt'][:200]!r}"
    )
    print("[2/4] Preflight VERIFIED: Thinking effort level: 0 renders cleanly!", flush=True)

    out_dir = Path("/tmp/round4_grpo_out")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grpo_cfg = yaml.safe_load(Path("/tmp/aurora_round4_offline_grpo.yaml").read_text(encoding="utf-8"))
    grpo_cfg["model_name_or_path"] = str(merged_dir)
    grpo_cfg["dataset"] = ["/tmp/round4_3role_grpo_v1.jsonl"]
    grpo_cfg["output_dir"] = str(out_dir)
    grpo_cfg["learning_rate"] = float(learning_rate)
    grpo_cfg["kl_beta"] = float(kl_beta)
    grpo_cfg["num_train_epochs"] = float(num_train_epochs)
    grpo_cfg["save_steps"] = int(save_steps)
    grpo_cfg["eval_steps"] = int(save_steps)
    cfg_live = Path("/tmp/round4_live_grpo.yaml")
    cfg_live.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")

    # 3/4 Launch Halo 1.3.0 Offline GRPO with live checkpoint composition + HF upload + soft deadline!
    print("[3/4] Launching Halo 1.3.0 scripts/training/grpo/offline.py...", flush=True)
    uploaded_ckpts: set[str] = set()
    composed_root = Path("/mnt/halo/checkpoints/round4_3role_v1")
    composed_root.mkdir(parents=True, exist_ok=True)

    def _compose_and_upload_ckpt(ckpt_dir: Path, name: str) -> None:
        dst = composed_root / name
        max_err = compose_exact_lora_adapters(parent_dir, ckpt_dir, dst)
        ts_src = ckpt_dir / "trainer_state.json"
        if ts_src.exists():
            shutil.copy2(ts_src, dst / "trainer_state.json")
        volume.commit()
        api.upload_folder(
            folder_path=str(dst),
            path_in_repo=f"{RUN_TAG}/{name}",
            repo_id=OUTPUT_HF_REPO,
            repo_type="model",
        )
        print(f"  ✓ Composed (r=64, max_err={max_err:.2e}) & uploaded -> {OUTPUT_HF_REPO}/{RUN_TAG}/{name}", flush=True)

    os.chdir("/workspace")
    proc_tr = subprocess.Popen(
        ["python", "-u", "scripts/training/grpo/offline.py", str(cfg_live)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert proc_tr.stdout is not None
    sel = selectors.DefaultSelector()
    sel.register(proc_tr.stdout, selectors.EVENT_READ)
    last_scan = time.time()
    soft_stopped = False

    while True:
        events = sel.select(timeout=15.0)
        for key, _ in events:
            line = key.fileobj.readline()
            if line:
                print(line, end="", flush=True)
        now = time.time()
        if now - last_scan >= 30.0:
            last_scan = now
            for ck in sorted(out_dir.glob("checkpoint-*")):
                if ck.name not in uploaded_ckpts and (ck / "adapter_model.safetensors").exists() and (ck / "trainer_state.json").exists():
                    try:
                        _compose_and_upload_ckpt(ck, ck.name)
                        uploaded_ckpts.add(ck.name)
                    except Exception as exc:
                        print(f"  [warn] incremental upload {ck.name} deferred: {exc}", flush=True)
        if now - t0 >= SOFT_DEADLINE_SECS and proc_tr.poll() is None:
            print(f"[SOFT DEADLINE] Reached {SOFT_DEADLINE_SECS}s — gracefully terminating trainer to preserve all checkpoints", flush=True)
            soft_stopped = True
            os.killpg(proc_tr.pid, signal.SIGTERM)
            try:
                proc_tr.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc_tr.pid, signal.SIGKILL)
            break
        if proc_tr.poll() is not None:
            # Drain remaining output
            for rem in proc_tr.stdout:
                print(rem, end="", flush=True)
            break

    rc = proc_tr.wait()
    print(f"[4/4] Trainer exited rc={rc} soft_stopped={soft_stopped} — finalizing all checkpoints...", flush=True)
    for ck in sorted(out_dir.glob("checkpoint-*")):
        if ck.name not in uploaded_ckpts and (ck / "adapter_model.safetensors").exists():
            _compose_and_upload_ckpt(ck, ck.name)
            uploaded_ckpts.add(ck.name)
    if (out_dir / "adapter_model.safetensors").exists():
        _compose_and_upload_ckpt(out_dir, "final")
        uploaded_ckpts.add("final")
    ts_root = out_dir / "trainer_state.json"
    if ts_root.exists():
        api.upload_file(
            path_or_fileobj=str(ts_root),
            path_in_repo=f"{RUN_TAG}/trainer_state.json",
            repo_id=OUTPUT_HF_REPO,
            repo_type="model",
        )
    volume.commit()
    elapsed = round(time.time() - t0, 1)
    cost = round((elapsed / 3600.0) * HOURLY_USD, 4)
    summary = {
        "rc": rc,
        "soft_stopped": soft_stopped,
        "uploaded_checkpoints": sorted(uploaded_ckpts),
        "output_repo": f"{OUTPUT_HF_REPO}/{RUN_TAG}",
        "elapsed_sec": elapsed,
        "est_cost_usd": cost,
    }
    print(f"[R4 GRPO DONE] {json.dumps(summary)}", flush=True)
    if rc != 0 and not soft_stopped:
        raise RuntimeError(f"Halo offline GRPO failed rc={rc}")
    return summary


@app.local_entrypoint()
def main(learning_rate: float = 1.5e-5, kl_beta: float = 0.015, num_train_epochs: float = 1.0, save_steps: int = 50) -> None:
    print("Preflight:", json.dumps(_preflight(), indent=2), flush=True)
    res = train_r4_grpo.remote(
        learning_rate=learning_rate,
        kl_beta=kl_beta,
        num_train_epochs=num_train_epochs,
        save_steps=save_steps,
    )
    print("Training result:", json.dumps(res, indent=2), flush=True)
