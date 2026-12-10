#!/usr/bin/env python3
"""
Final Zero-Token Offline GPU Verification for White Circle Halo Competition (`Aurora-R1`):
  1. Merges root-level `austin-starks/Aurora-R1` (r=64, alpha=128) cleanly from HF into cached
     `thinkingmachines/Inkling-2-Mini@fcd43a42` on Modal `halo-runs` (~3m on 1x H200).
  2. Runs 3 independent greedy repeats (`seed=42, 43, 44`) of ALL 5 offline suites
     (`planner_chrono_39`, `exec48`, `constraint_eval_30`, `authoring_eval_100`, `test_universe_c`)
     via `aurora/scripts/evalAurora3RoleOffline.py --backend sglang` against local SGLang (zero external API keys).
  3. In the SAME container, swaps local SGLang to Base `thinkingmachines/Inkling-2-Mini@fcd43a42`
     and evaluates Role-1 `planner_chrono_39` (replacing the 0.0 baseline placeholder in submission.yaml).
  4. Returns all prediction JSONLs + exact per-repeat wall timings so deterministic scoring runs on local CPU ($0 GPU).

Dry-run ($0):
  AURORA_DRY_RUN=1 python3 aurora/scripts/modalFinal3RepeatVerify.py
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

COMP_ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "halo-competition")))
PRIV_ROOT = Path(__file__).resolve().parents[2]
DATA = COMP_ROOT / "data"
FIX_SCRIPT = COMP_ROOT / "aurora_pro/infra/fix_inkling_bf16_for_sglang.py"
OUT_ROOT = DATA / "stage16/final_3repeat_verify"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ADAPTER_REPO = "austin-starks/Aurora-R1"
MERGED_NAME = "aurora_r1_root_verified_sglang"
ALL_5_SUITES = "planner_chrono_39,exec48,constraint_eval_30,authoring_eval_100,test_universe_c"
REPEATS = [42, 43, 44]

HALO_IMG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SGLANG_IMG = "lmsysorg/sglang:inkling-2-mini"
MERGE_HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 96, 2)  # $6.13/h
EVAL_HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 64, 2)   # $5.88/h

EVAL_FILES = {
    "stage16/planner_v1_eval_chrono.jsonl": DATA / "stage16/planner_v1_eval_chrono.jsonl",
    "stage16/planner_allowed_steps.json": DATA / "stage16/planner_allowed_steps.json",
    "eval_bundle/test_bakeoff.jsonl": DATA / "releases/2026-12-01-v6/public/test_bakeoff.jsonl",
    "eval_bundle/test_chrono.jsonl": DATA / "releases/2026-12-01-v6/public/test_chrono.jsonl",
    "eval_bundle/constraint_obedience_eval_30.jsonl": DATA / "eval/constraint_obedience_eval_30.jsonl",
    "eval_bundle/authoring_eval_100.jsonl": DATA / "eval/authoring_eval_100.jsonl",
    "round2_v2/prompts/round2_eval_test_universe_c_pit2024_v2.jsonl": DATA / "round2/round2_eval_test_universe_c_pit2024_v2.jsonl",
}

DRY_RUN = os.environ.get("AURORA_DRY_RUN", "0") == "1"


def _preflight() -> Dict[str, Any]:
    assert FIX_SCRIPT.is_file(), f"Missing {FIX_SCRIPT}"
    assert (PRIV_ROOT / "aurora/scripts/evalAurora3RoleOffline.py").is_file()
    for rel, p in EVAL_FILES.items():
        if not p.is_file():
            # Allow planner_allowed_steps.json fallback from aurora_planner_v1_assets.json if missing locally
            if rel == "stage16/planner_allowed_steps.json":
                continue
            raise FileNotFoundError(f"Missing eval input {rel}: {p}")
    est_merge_h = 0.06
    est_eval_h = 0.34
    cap_merge_h = 15.0 / 60.0
    cap_eval_h = 35.0 / 60.0
    return {
        "mode": "DRY_RUN_NO_GPU" if DRY_RUN else "LIVE_MODAL_FINAL_VERIFY",
        "adapterRepo": ADAPTER_REPO,
        "repeats": REPEATS,
        "suites": ALL_5_SUITES.split(","),
        "mergeHourlyUsd": MERGE_HOURLY_USD,
        "evalHourlyUsd": EVAL_HOURLY_USD,
        "estTotalUsd": round(est_merge_h * MERGE_HOURLY_USD + est_eval_h * EVAL_HOURLY_USD, 2),
        "hardCapUsd": round(cap_merge_h * MERGE_HOURLY_USD + cap_eval_h * EVAL_HOURLY_USD, 2),
    }


if DRY_RUN:
    print(json.dumps(_preflight(), indent=2))
    raise SystemExit(0)

import modal

app = modal.App("aurora-r1-final-3repeat-verify")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

if modal.is_local():
    _preflight()
    halo_merge_image = (
        modal.Image.from_registry(HALO_IMG)
        .entrypoint([])
        .env({"HF_HUB_DISABLE_XET": "1", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
        .add_local_file(str(FIX_SCRIPT), "/tmp/fix_inkling_bf16_for_sglang.py")
    )
    sglang_eval_image = (
        modal.Image.from_registry(SGLANG_IMG)
        .run_commands("python3 -c 'import huggingface_hub' 2>/dev/null || pip install -q --break-system-packages huggingface_hub")
        .env({"HF_HUB_DISABLE_XET": "1", "HF_HOME": "/mnt/halo/hf"})
        .add_local_file(
            str(PRIV_ROOT / "aurora/scripts/evalAurora3RoleOffline.py"),
            "/workspace/aurora/scripts/evalAurora3RoleOffline.py",
        )
    )
    for _rel, _p in EVAL_FILES.items():
        if _p.is_file():
            sglang_eval_image = sglang_eval_image.add_local_file(str(_p), f"/tmp/eval_data/{_rel}")
else:
    halo_merge_image = modal.Image.from_registry(HALO_IMG).entrypoint([])
    sglang_eval_image = modal.Image.from_registry(SGLANG_IMG)


@app.function(
    image=halo_merge_image,
    gpu="H200:1",
    cpu=8,
    memory=96 * 1024,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=15 * 60,
)
def merge_aurora_r1_root(force: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    out_dir = Path("/mnt/halo/merged") / MERGED_NAME
    marker = out_dir / ".aurora_root_verified.json"
    if (not force) and marker.exists() and (out_dir / "config.json").exists():
        return {"reused": True, "merged_dir": str(out_dir), "elapsed_sec": round(time.time() - t0, 1), "cost_usd": 0.01}

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import torch
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    # Download cleanly from root of austin-starks/Aurora-R1 (exact judge repo layout!)
    adapter_dir = Path(
        snapshot_download(
            repo_id=ADAPTER_REPO,
            repo_type="model",
            local_dir="/tmp/aurora_r1_root_adapter",
        )
    )
    assert (adapter_dir / "adapter_model.safetensors").exists(), f"Missing root adapter in {adapter_dir}"
    assert (adapter_dir / "adapter_config.json").exists(), f"Missing root adapter_config in {adapter_dir}"

    base_snap = Path(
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
        config=cfg,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    if hasattr(merged.config, "quantization_config"):
        delattr(merged.config, "quantization_config")

    stage = Path("/tmp/aurora_r1_merged_stage")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    for pat in ("*.py", "*.jinja"):
        for src in base_snap.glob(pat):
            shutil.copy2(src, stage / src.name)
    merged.save_pretrained(str(stage), safe_serialization=True)
    proc.save_pretrained(str(stage))
    del peft_model, merged, base_model
    torch.cuda.empty_cache()

    subprocess.run(["python3", "/tmp/fix_inkling_bf16_for_sglang.py", str(stage)], check=True)
    sys.path.insert(0, "/tmp")
    import fix_inkling_bf16_for_sglang as fixer  # type: ignore
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    idx_p = stage / "model.safetensors.index.json"
    idx_d = json.loads(idx_p.read_text(encoding="utf-8")) if idx_p.exists() else None
    sh_list = sorted(set((idx_d.get("weight_map") or {}).values())) if idx_d else ["model.safetensors"]
    bdelta = 0
    for sh_n in sh_list:
        sp = stage / sh_n
        hdr = fixer.read_safetensors_header(sp)
        need_bf = [k for k, m in hdr.items() if k != "__metadata__" and (not fixer.is_f32_control_tensor(k)) and m.get("dtype") == "F32"]
        if not need_bf:
            continue
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            md = f.metadata() or {"format": "pt"}
        ts = load_file(str(sp), device="cpu")
        for k in need_bf:
            ot = ts[k]
            nt_t = ot.to(torch.bfloat16).contiguous()
            bdelta += nt_t.numel() * nt_t.element_size() - ot.numel() * ot.element_size()
            ts[k] = nt_t
        tp = sp.with_suffix(".safetensors.bf16tmp")
        save_file(ts, str(tp), metadata=md)
        os.replace(tp, sp)
    if idx_d is not None and bdelta != 0 and isinstance((idx_d.get("metadata") or {}).get("total_size"), int):
        idx_d["metadata"]["total_size"] += bdelta
        idx_p.write_text(json.dumps(idx_d, indent=2) + "\n", encoding="utf-8")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in stage.iterdir():
        if item.is_file():
            shutil.copy2(item, out_dir / item.name)
    marker.write_text(json.dumps({"adapter_repo": ADAPTER_REPO, "base_rev": PINNED_REV}, indent=2), encoding="utf-8")
    volume.commit()
    elapsed = round(time.time() - t0, 1)
    return {"reused": False, "merged_dir": str(out_dir), "elapsed_sec": elapsed, "cost_usd": round((elapsed / 3600) * MERGE_HOURLY_USD, 4)}


def _start_sglang(model_path: str, served_name: str, log_path: str):
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        [
            "python3", "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--served-model-name", served_name,
            "--tp", "1", "--ep", "1",
            "--attention-backend", "fa4",
            "--bf16-gemm-backend", "torch",
            "--dtype", "bfloat16",
            "--page-size", "128",
            "--context-length", "20480",
            "--mem-fraction-static", "0.85",
            "--disable-prefill-cuda-graph",
            "--cuda-graph-max-bs-decode", "32",
            "--grammar-backend", "xgrammar",
            "--reasoning-parser", "inkling",
            "--tool-call-parser", "inkling2",
            "--host", "127.0.0.1", "--port", "8000",
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    base_url = "http://127.0.0.1:8000/v1"
    ready = False
    for _ in range(180):
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"{base_url}/models", timeout=3).read()
            ready = True
            break
        except OSError:
            time.sleep(3)
    if not ready:
        log_f.flush()
        tail = Path(log_path).read_text(errors="ignore")[-4000:]
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        log_f.close()
        raise RuntimeError(f"SGLang failed to boot ({served_name}):\n{tail}")
    return proc, log_f, base_url


def _stop_sglang(proc, log_f) -> None:
    try:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15)
    except Exception:
        pass
    try:
        log_f.close()
    except Exception:
        pass
    time.sleep(3.0)


@app.function(
    image=sglang_eval_image,
    gpu="H200:1",
    cpu=8,
    memory=64 * 1024,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=35 * 60,
)
def run_3repeat_and_base_role1(merged_dir: str, workers: int = 16) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    sys.path.insert(0, "/workspace/aurora/scripts")
    import evalAurora3RoleOffline as ev  # type: ignore

    eval_data = Path("/tmp/eval_data")
    # Stage merged weights on fast local NVMe if room
    local_ckpt = Path("/tmp/aurora_r1_local")
    if shutil.disk_usage("/tmp").free / (1024 ** 3) >= 65.0:
        shutil.copytree(merged_dir, local_ckpt, dirs_exist_ok=True)
        aurora_path = str(local_ckpt)
    else:
        aurora_path = merged_dir

    # --- PART A: Aurora-R1 3-repeat zero-token generation across all 5 suites ---
    t_boot_a = time.time()
    proc, log_f, base_url = _start_sglang(aurora_path, "aurora-r1", "/tmp/sglang_aurora.log")
    aurora_boot_s = round(time.time() - t_boot_a, 1)
    print(f"AURORA_R1 SGLANG READY in {aurora_boot_s}s", flush=True)

    aurora_repeats: Dict[str, Dict[str, str]] = {}
    repeat_timings_s: Dict[str, float] = {}
    suites_list = ALL_5_SUITES.split(",")
    try:
        for seed in REPEATS:
            ts = time.time()
            out_dir = Path(f"/tmp/preds_aurora_seed{seed}")
            ev._generate_all_suites_sglang(
                sglang_url=base_url,
                served_model="aurora-r1",
                eval_dir=eval_data,
                out_dir=out_dir,
                suites=suites_list,
                seed=seed,
                workers=workers,
            )
            dt = round(time.time() - ts, 1)
            repeat_timings_s[f"seed_{seed}"] = dt
            aurora_repeats[f"seed_{seed}"] = {
                s: (out_dir / f"{s}.jsonl").read_text(encoding="utf-8")
                for s in suites_list
            }
            print(f"  Completed Aurora-R1 repeat seed={seed} (277 prompts) in {dt}s", flush=True)
    finally:
        _stop_sglang(proc, log_f)
        if local_ckpt.exists():
            shutil.rmtree(local_ckpt, ignore_errors=True)

    # --- PART B: Base Inkling-2-Mini@fcd43a42 Role-1 planner_chrono_39 ---
    from huggingface_hub import snapshot_download

    base_snap = snapshot_download(repo_id=BASE_MODEL, revision=PINNED_REV)
    t_boot_b = time.time()
    proc_b, log_fb, base_url_b = _start_sglang(str(base_snap), "base-inkling", "/tmp/sglang_base.log")
    base_boot_s = round(time.time() - t_boot_b, 1)
    print(f"BASE_INKLING SGLANG READY in {base_boot_s}s", flush=True)

    base_planner_txt = ""
    base_gen_s = 0.0
    try:
        tb = time.time()
        out_b = Path("/tmp/preds_base_role1")
        ev._generate_all_suites_sglang(
            sglang_url=base_url_b,
            served_model="base-inkling",
            eval_dir=eval_data,
            out_dir=out_b,
            suites=["planner_chrono_39"],
            seed=42,
            workers=workers,
        )
        base_gen_s = round(time.time() - tb, 1)
        base_planner_txt = (out_b / "planner_chrono_39.jsonl").read_text(encoding="utf-8")
        print(f"  Completed Base Inkling planner_chrono_39 (39 prompts) in {base_gen_s}s", flush=True)
    finally:
        _stop_sglang(proc_b, log_fb)

    elapsed = round(time.time() - t0, 1)
    return {
        "aurora_boot_s": aurora_boot_s,
        "repeat_timings_s": repeat_timings_s,
        "base_boot_s": base_boot_s,
        "base_gen_s": base_gen_s,
        "elapsed_sec": elapsed,
        "cost_usd": round((elapsed / 3600) * EVAL_HOURLY_USD, 4),
        "aurora_repeats": aurora_repeats,
        "base_planner_chrono_39": base_planner_txt,
    }


@app.local_entrypoint()
def main(force_merge: bool = False) -> None:
    m_res = merge_aurora_r1_root.remote(force=force_merge)
    print("Merge:", json.dumps(m_res, indent=2), flush=True)
    e_res = run_3repeat_and_base_role1.remote(merged_dir=m_res["merged_dir"])

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for seed_key, suites_map in e_res["aurora_repeats"].items():
        sdir = OUT_ROOT / seed_key
        sdir.mkdir(parents=True, exist_ok=True)
        for sname, txt in suites_map.items():
            (sdir / f"{sname}.jsonl").write_text(txt, encoding="utf-8")
    bdir = OUT_ROOT / "base_inkling_role1"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "planner_chrono_39.jsonl").write_text(e_res["base_planner_chrono_39"], encoding="utf-8")

    summary = {
        "adapter_repo": ADAPTER_REPO,
        "base_model": BASE_MODEL,
        "base_rev": PINNED_REV,
        "merge": m_res,
        "eval_timings": {
            "aurora_boot_s": e_res["aurora_boot_s"],
            "repeat_timings_s": e_res["repeat_timings_s"],
            "base_boot_s": e_res["base_boot_s"],
            "base_gen_s": e_res["base_gen_s"],
            "eval_elapsed_sec": e_res["elapsed_sec"],
            "eval_cost_usd": e_res["cost_usd"],
            "total_cost_usd": round(float(m_res["cost_usd"]) + float(e_res["cost_usd"]), 4),
        },
    }
    (OUT_ROOT / "gpu_run_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("GPU RECEIPT:", json.dumps(summary, indent=2), flush=True)
