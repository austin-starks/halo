#!/usr/bin/env python3
"""
Track A Round 4 — Fast On-Policy Rollouts from `round3_3role_v1/checkpoint-200` on Modal 1x H200 via SGLang.

Two clean, idempotent, volume-shared Modal functions (ZERO 50GB internet transfers):
  1. `merge_r3_ckpt200_for_sglang` (`halo:hopper-1.3.0`, H200:1, ~3-4m, 15m hard cap):
       Merges `austin-starks/aurora-inkling-round3-grpo/round3_3role_v1/checkpoint-200` (r=48, alpha=96)
       into cached `thinkingmachines/Inkling-2-Mini@fcd43a42` on `halo-runs`, runs `fix_inkling_bf16_for_sglang.py`,
       and caches `/mnt/halo/merged/r3_ckpt200_bf16_sglang` on `halo-runs`.
  2. `run_r4_sglang_rollouts` (`lmsysorg/sglang:inkling-2-mini`, H200:1, ~20-30m, 60m hard cap):
       Serves the merged checkpoint with SGLang RadixAttention prefix caching (32 concurrent workers):
         - Role 3: 360 Universe-A daily prompts x K=16 (T=0.70..1.08) = 5,760 completions
         - Role 1:  60 Planner V1 prompts       x K=4  (T=0.50..1.00) =   240 completions
         - Role 2:  30 Executor V6 prompts      x K=6  (T=0.40..1.05) =   180 completions
       Streams results to `halo-runs`, uploads to private HF (`round4_v1/rollouts/r4_ckpt200_sglang/`),
       and returns exact wall-clock duration and USD cost.

Dry-run preflight ($0 GPU):
  AURORA_DRY_RUN=1 python3 aurora/scripts/modalRound4SglangRollouts.py

Live launch (after explicit spend approval):
  modal run aurora/scripts/modalRound4SglangRollouts.py
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "halo-competition")))
FIX_SCRIPT = ROOT / "aurora_pro/infra/fix_inkling_bf16_for_sglang.py"
R4_DIR = ROOT / "data/round4"
ROLE3_PROMPTS_LOCAL = R4_DIR / "round4_role3_prompts_360.jsonl"
GUARD_PROMPTS_LOCAL = R4_DIR / "round4_guard_prompts_90.jsonl"
LOCAL_OUT_DIR = R4_DIR / "rollouts/r4_ckpt200_sglang"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ADAPTER_REPO = "austin-starks/aurora-inkling-round3-grpo"
ADAPTER_SUBDIR = "round3_3role_v1/checkpoint-200"
DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"
HF_OUT_PREFIX = "round4_v1/rollouts/r4_ckpt200_sglang"

MERGED_VOL_DIR = "/mnt/halo/merged/r3_ckpt200_bf16_sglang"
MERGED_READY_MARKER = f"{MERGED_VOL_DIR}/_READY_R4_SGLANG.json"
ROLLOUT_VOL_DIR = "/mnt/halo/rollouts/r4_ckpt200_sglang"

HALO_IMG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SGLANG_IMG = "lmsysorg/sglang:inkling-2-mini"

MERGE_TIMEOUT_SECS = 15 * 60
ROLLOUT_TIMEOUT_SECS = 60 * 60
SOFT_DEADLINE_SECS = ROLLOUT_TIMEOUT_SECS - 240  # Keep 4m uncontested for HF upload & volume commit

MERGE_HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 96, 2)    # $6.13/hr
ROLLOUT_HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 64, 2)  # $5.88/hr

TEMP_LADDER_ROLE3_K16 = [
    0.70, 0.72, 0.75, 0.78,
    0.80, 0.82, 0.85, 0.88,
    0.90, 0.92, 0.95, 0.98,
    1.00, 1.02, 1.05, 1.08,
]
TEMP_LADDER_PLANNER_K4 = [0.50, 0.70, 0.85, 1.00]
TEMP_LADDER_EXEC_K6 = [0.40, 0.55, 0.70, 0.85, 0.95, 1.05]

DRY_RUN = os.environ.get("AURORA_DRY_RUN", "0") == "1"


def _preflight_local() -> Dict[str, Any]:
    for p in (FIX_SCRIPT, ROLE3_PROMPTS_LOCAL, GUARD_PROMPTS_LOCAL):
        assert p.is_file(), f"Missing required file: {p}"
    r3_rows = [json.loads(l) for l in ROLE3_PROMPTS_LOCAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    g_rows = [json.loads(l) for l in GUARD_PROMPTS_LOCAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_plan = sum(1 for r in g_rows if r.get("task_type") == "planner_v1")
    n_exec = sum(1 for r in g_rows if r.get("task_type") == "executor_guard")
    assert len(r3_rows) == 360 and n_plan == 60 and n_exec == 30, f"Unexpected counts: {len(r3_rows)}, {n_plan}, {n_exec}"
    return {
        "mode": "DRY_RUN_NO_GPU" if DRY_RUN else "LIVE_MODAL_R4_ROLLOUTS",
        "parentAdapter": f"{ADAPTER_REPO}/{ADAPTER_SUBDIR}",
        "role3Prompts": len(r3_rows),
        "role3Completions": len(r3_rows) * len(TEMP_LADDER_ROLE3_K16),
        "plannerPrompts": n_plan,
        "plannerCompletions": n_plan * len(TEMP_LADDER_PLANNER_K4),
        "execPrompts": n_exec,
        "execCompletions": n_exec * len(TEMP_LADDER_EXEC_K6),
        "totalCompletions": (
            len(r3_rows) * len(TEMP_LADDER_ROLE3_K16)
            + n_plan * len(TEMP_LADDER_PLANNER_K4)
            + n_exec * len(TEMP_LADDER_EXEC_K6)
        ),
        "mergeContainer": {"gpu": "H200:1", "hourlyUsd": MERGE_HOURLY_USD, "hardCapMin": MERGE_TIMEOUT_SECS // 60},
        "rolloutContainer": {"gpu": "H200:1", "hourlyUsd": ROLLOUT_HOURLY_USD, "hardCapMin": ROLLOUT_TIMEOUT_SECS // 60},
        "estTotalUsd": round(0.08 * MERGE_HOURLY_USD + 0.45 * ROLLOUT_HOURLY_USD, 2),
        "hardCeilingUsd": round((MERGE_TIMEOUT_SECS / 3600) * MERGE_HOURLY_USD + (ROLLOUT_TIMEOUT_SECS / 3600) * ROLLOUT_HOURLY_USD, 2),
    }


if DRY_RUN:
    print(json.dumps(_preflight_local(), indent=2))
    raise SystemExit(0)

import modal

app = modal.App("aurora-tracka-round4-sglang-rollouts")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

if modal.is_local():
    _preflight_local()
    halo_merge_image = (
        modal.Image.from_registry(HALO_IMG)
        .entrypoint([])
        .env(
            {
                "HF_HUB_DISABLE_XET": "1",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
            }
        )
        .add_local_file(str(FIX_SCRIPT), "/tmp/fix_inkling_bf16_for_sglang.py")
    )
    sglang_rollout_image = (
        modal.Image.from_registry(SGLANG_IMG)
        .run_commands("python3 -c 'import huggingface_hub' 2>/dev/null || pip install -q --break-system-packages huggingface_hub")
        .env({"HF_HUB_DISABLE_XET": "1", "HF_HOME": "/mnt/halo/hf"})
        .add_local_file(str(FIX_SCRIPT), "/tmp/fix_inkling_bf16_for_sglang.py")
        .add_local_file(str(ROLE3_PROMPTS_LOCAL), "/tmp/round4_role3_prompts_360.jsonl")
        .add_local_file(str(GUARD_PROMPTS_LOCAL), "/tmp/round4_guard_prompts_90.jsonl")
    )
else:
    halo_merge_image = modal.Image.from_registry(HALO_IMG).entrypoint([])
    sglang_rollout_image = modal.Image.from_registry(SGLANG_IMG)


@app.function(
    image=halo_merge_image,
    gpu="H200:1",
    cpu=8,
    memory=96 * 1024,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=MERGE_TIMEOUT_SECS,
)
def merge_r3_ckpt200_for_sglang(force: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    marker = Path(MERGED_READY_MARKER)
    if marker.exists() and not force:
        info = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[MERGE] Reusing cached merged SGLang checkpoint on halo-runs: {info}", flush=True)
        return {"reused": True, "elapsed_sec": round(time.time() - t0, 1), "cost_usd": round(((time.time() - t0) / 3600) * MERGE_HOURLY_USD, 4)}

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import torch
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    out_dir = Path(MERGED_VOL_DIR)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)

    print(f"[MERGE 1/4] Downloading {ADAPTER_REPO}/{ADAPTER_SUBDIR}...", flush=True)
    adapter_root = Path(
        snapshot_download(
            repo_id=ADAPTER_REPO,
            repo_type="model",
            allow_patterns=[f"{ADAPTER_SUBDIR}/*"],
            local_dir="/tmp/r3_ckpt200_adapter",
        )
    )
    adapter_dir = adapter_root / ADAPTER_SUBDIR
    assert (adapter_dir / "adapter_model.safetensors").exists(), f"Missing adapter in {adapter_dir}"
    acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    print(f"[MERGE 1/4] Loaded adapter config: r={acfg.get('r')}, alpha={acfg.get('lora_alpha')}", flush=True)

    print(f"[MERGE 2/4] Loading cached {BASE_MODEL}@{PINNED_REV[:8]} + merging LoRA on H200...", flush=True)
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
        config=cfg,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    if hasattr(merged.config, "quantization_config"):
        delattr(merged.config, "quantization_config")

    print(f"[MERGE 3/4] Saving merged BF16 checkpoint to /tmp then fixing for SGLang...", flush=True)
    local_stage = Path("/tmp/r3_ckpt200_bf16_stage")
    if local_stage.exists():
        shutil.rmtree(local_stage)
    local_stage.mkdir(parents=True, exist_ok=True)
    for pat in ("*.py", "*.jinja"):
        for src in base_snapshot_dir.glob(pat):
            shutil.copy2(src, local_stage / src.name)
    merged.save_pretrained(str(local_stage), safe_serialization=True)
    proc.save_pretrained(str(local_stage))
    del peft_model, merged, base_model
    torch.cuda.empty_cache()

    subprocess.run(["python3", "/tmp/fix_inkling_bf16_for_sglang.py", str(local_stage)], check=True)

    print(f"[MERGE 4/4] Syncing repaired checkpoint to {out_dir} and committing volume...", flush=True)
    for item in local_stage.iterdir():
        dst = out_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
    meta = {
        "base_model": BASE_MODEL,
        "pinned_rev": PINNED_REV,
        "adapter": f"{ADAPTER_REPO}/{ADAPTER_SUBDIR}",
        "lora_r": acfg.get("r"),
        "lora_alpha": acfg.get("lora_alpha"),
        "sglang_repaired": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    marker.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    elapsed = round(time.time() - t0, 1)
    cost = round((elapsed / 3600.0) * MERGE_HOURLY_USD, 4)
    print(f"[MERGE DONE] elapsed={elapsed}s est_cost=${cost:.4f}", flush=True)
    return {"reused": False, "elapsed_sec": elapsed, "cost_usd": cost, "meta": meta}


def _sglang_sample_one(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        "reasoning_effort": "none",
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        return {
            "ok": True,
            "content": str(msg.get("content") or ""),
            "reasoning_content": str(msg.get("reasoning_content") or ""),
            "finish_reason": ch.get("finish_reason"),
            "usage": data.get("usage") or {},
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        return {"ok": False, "content": "", "error": str(exc)[:240], "elapsed": round(time.perf_counter() - t0, 2)}


def _normalize_inkling_sglang_dtypes(ckpt_dir: Path) -> None:
    """Enforce exact Inkling-2-Mini SGLang precision: ONLY the 74 control tensors in F32; ALL other tensors in BF16."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, "/tmp")
    import fix_inkling_bf16_for_sglang as fixer  # type: ignore

    fixer.fix_checkpoint(ckpt_dir)
    idx_path = ckpt_dir / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else None
    shards = sorted(set((idx_data.get("weight_map") or {}).values())) if idx_data else ["model.safetensors"]
    demoted_total = 0
    bytes_delta = 0
    for sh_name in shards:
        sh_path = ckpt_dir / sh_name
        hdr = fixer.read_safetensors_header(sh_path)
        need_bf16 = [k for k, m in hdr.items() if k != "__metadata__" and (not fixer.is_f32_control_tensor(k)) and m.get("dtype") == "F32"]
        if not need_bf16:
            continue
        with safe_open(str(sh_path), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {"format": "pt"}
        tensors = load_file(str(sh_path), device="cpu")
        for k in need_bf16:
            old_t = tensors[k]
            new_t = old_t.to(torch.bfloat16).contiguous()
            bytes_delta += new_t.numel() * new_t.element_size() - old_t.numel() * old_t.element_size()
            tensors[k] = new_t
            demoted_total += 1
        tmp_p = sh_path.with_suffix(".safetensors.bf16tmp")
        save_file(tensors, str(tmp_p), metadata=metadata)
        os.replace(tmp_p, sh_path)
        # Verify exact parity
        vhdr = fixer.read_safetensors_header(sh_path)
        bad = [
            (k, m.get("dtype"))
            for k, m in vhdr.items()
            if k != "__metadata__" and (
                (fixer.is_f32_control_tensor(k) and m.get("dtype") != "F32")
                or ((not fixer.is_f32_control_tensor(k)) and m.get("dtype") != "BF16")
            )
        ]
        assert not bad, f"Post-normalize dtype mismatch in {sh_name}: {bad[:5]}"
    if idx_data is not None and bytes_delta != 0:
        meta = idx_data.get("metadata") or {}
        if isinstance(meta.get("total_size"), int):
            meta["total_size"] = meta["total_size"] + bytes_delta
            idx_data["metadata"] = meta
            idx_path.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")
    print(f"[SGLANG_DTYPE_NORM_OK] dir={ckpt_dir} demoted_f32_to_bf16={demoted_total} bytes_delta={bytes_delta}", flush=True)


@app.function(
    image=sglang_rollout_image,
    gpu="H200:1",
    cpu=8,
    memory=64 * 1024,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=ROLLOUT_TIMEOUT_SECS,
)
def run_r4_sglang_rollouts(workers: int = 32, base_seed: int = 2026120701) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    assert Path(MERGED_READY_MARKER).exists(), f"Missing merged checkpoint marker {MERGED_READY_MARKER}"
    Path(ROLLOUT_VOL_DIR).mkdir(parents=True, exist_ok=True)

    print("=== [R4 ROLLOUTS 1/4] Staging merged checkpoint & starting SGLang ===", flush=True)
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /tmp", shell=True, check=True)

    # Copy to fast local NVMe /tmp if space allows (>= 65 GiB free)
    local_ckpt = Path("/tmp/r3_ckpt200_sglang")
    free_gb = shutil.disk_usage("/tmp").free / (1024 ** 3)
    if free_gb >= 65.0:
        if not local_ckpt.exists():
            t_cp = time.time()
            shutil.copytree(MERGED_VOL_DIR, local_ckpt, dirs_exist_ok=True)
            print(f"Copied merged ckpt to /tmp in {time.time() - t_cp:.1f}s", flush=True)
        model_path = str(local_ckpt)
    else:
        model_path = MERGED_VOL_DIR

    # Repair stray non-control F32 tensors (e.g. k_sconv.weight) -> exact Inkling-2-Mini SGLang BF16/F32 parity
    _normalize_inkling_sglang_dtypes(Path(model_path))

    served = "aurora-r3-ckpt200"
    server_log = open("/tmp/sglang.log", "wb")
    server = subprocess.Popen(
        [
            "python3", "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--served-model-name", served,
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
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    base_url = "http://127.0.0.1:8000/v1"
    ready = False
    for _ in range(180):
        if server.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"{base_url}/models", timeout=3).read()
            ready = True
            break
        except OSError:
            time.sleep(3)
    if not ready:
        server_log.flush()
        tail = Path("/tmp/sglang.log").read_text(errors="ignore")[-4000:]
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
        raise RuntimeError(f"SGLang failed to boot:\n{tail}")
    print(f"SGLANG_READY in {time.time() - t0:.1f}s", flush=True)

    role3_rows = [json.loads(l) for l in Path("/tmp/round4_role3_prompts_360.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    guard_rows = [json.loads(l) for l in Path("/tmp/round4_guard_prompts_90.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def _clean_msgs(row: Dict[str, Any]) -> List[Dict[str, str]]:
        if "messages" in row and row["messages"]:
            msgs = [dict(m) for m in row["messages"]]
            while msgs and msgs[-1].get("role") == "assistant":
                msgs.pop()
            return msgs
        return [{"role": "user", "content": str(row["prompt"])}]

    role3_out = Path(ROLLOUT_VOL_DIR) / "role3_k16.jsonl"
    guard_out = Path(ROLLOUT_VOL_DIR) / "guard_pe.jsonl"

    # Resume support
    done_r3: set[str] = set()
    if role3_out.exists():
        for ln in role3_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_r3.add(str(json.loads(ln)["prompt_id"]))
    done_g: set[str] = set()
    if guard_out.exists():
        for ln in guard_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_g.add(str(json.loads(ln)["prompt_id"]))

    try:
        # 2/4 Fail-fast 3-role smoke check (verifies reasoning_effort='none' + non-empty content!)
        print("=== [R4 ROLLOUTS 2/4] 3-Role Smoke Verification ===", flush=True)
        for s_name, s_row, s_max in [
            ("role3", role3_rows[0], 512),
            ("planner", next(r for r in guard_rows if r["task_type"] == "planner_v1"), 512),
            ("executor", next(r for r in guard_rows if r["task_type"] == "executor_guard"), 512),
        ]:
            sm = _sglang_sample_one(base_url, served, _clean_msgs(s_row), temperature=0.0, top_p=1.0, max_tokens=s_max, seed=42)
            print(
                f"  smoke[{s_name}]: ok={sm['ok']} len={len(sm.get('content',''))} "
                f"reason_len={len(sm.get('reasoning_content',''))} fr={sm.get('finish_reason')} lat={sm['elapsed']}s",
                flush=True,
            )
            assert sm["ok"] and len(sm.get("content", "").strip()) > 10, f"Smoke failed for {s_name}: {sm}"
            assert not sm.get("reasoning_content", "").strip(), f"CRITICAL: reasoning leaked with effort=none on {s_name}!"

        # 3/4 High-throughput Prefix-Cached Rollout Loop
        print(f"=== [R4 ROLLOUTS 3/4] Generating Role-3 ({len(role3_rows) - len(done_r3)} pending x K=16) + Guard ({len(guard_rows) - len(done_g)} pending) ===", flush=True)
        total_ok = 0
        total_req = 0
        total_out_toks = 0
        stopped_early = False

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            # First run Guard 90 (fast: 420 completions total, ~1-2 min!) so Roles 1 & 2 are 100% banked early
            with guard_out.open("a", encoding="utf-8") as gfh:
                for gi, row in enumerate(guard_rows):
                    pid = str(row["prompt_id"])
                    if pid in done_g:
                        continue
                    if (time.time() - t0) >= SOFT_DEADLINE_SECS:
                        stopped_early = True
                        break
                    tt = str(row["task_type"])
                    ladder = TEMP_LADDER_PLANNER_K4 if tt == "planner_v1" else TEMP_LADDER_EXEC_K6
                    msgs = _clean_msgs(row)
                    futs = [
                        ex.submit(
                            _sglang_sample_one,
                            base_url,
                            served,
                            msgs,
                            temperature=temp,
                            top_p=0.95,
                            max_tokens=1024,
                            seed=base_seed + gi * 31 + ki,
                        )
                        for ki, temp in enumerate(ladder)
                    ]
                    samples = [f.result() for f in futs]
                    comps = [s["content"] for s in samples if s["ok"] and s["content"].strip()]
                    total_req += len(ladder)
                    total_ok += len(comps)
                    total_out_toks += sum(int((s.get("usage") or {}).get("completion_tokens") or 0) for s in samples)
                    rec = {
                        "prompt_id": pid,
                        "task_type": tt,
                        "temperatures": ladder,
                        "completions": comps,
                        "k_requested": len(ladder),
                        "k_ok": len(comps),
                    }
                    gfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    gfh.flush()
                    done_g.add(pid)
                    if len(done_g) % 15 == 0 or len(done_g) == len(guard_rows):
                        print(f"  [guard] {len(done_g)}/{len(guard_rows)} prompts ({time.time()-t0:.0f}s)", flush=True)
            volume.commit()

            # Next run Role-3 360 x K=16, processing 2 prompts (32 requests) in parallel so RadixAttention stays hot!
            pending_r3 = [(i, r) for i, r in enumerate(role3_rows) if str(r["prompt_id"]) not in done_r3]
            batch_prompts = max(1, workers // len(TEMP_LADDER_ROLE3_K16))
            with role3_out.open("a", encoding="utf-8") as rfh:
                for bstart in range(0, len(pending_r3), batch_prompts):
                    if (time.time() - t0) >= SOFT_DEADLINE_SECS:
                        stopped_early = True
                        print(f"[SOFT DEADLINE] Stopping cleanly at {len(done_r3)}/{len(role3_rows)} Role-3 prompts", flush=True)
                        break
                    chunk = pending_r3[bstart : bstart + batch_prompts]
                    fut_map: List[Tuple[Dict[str, Any], List[concurrent.futures.Future]]] = []
                    for ri, row in chunk:
                        msgs = _clean_msgs(row)
                        futs = [
                            ex.submit(
                                _sglang_sample_one,
                                base_url,
                                served,
                                msgs,
                                temperature=temp,
                                top_p=0.95,
                                max_tokens=2048,
                                seed=base_seed + 100000 + ri * 31 + ki,
                            )
                            for ki, temp in enumerate(TEMP_LADDER_ROLE3_K16)
                        ]
                        fut_map.append((row, futs))
                    for row, futs in fut_map:
                        pid = str(row["prompt_id"])
                        samples = [f.result() for f in futs]
                        comps = [s["content"] for s in samples if s["ok"] and s["content"].strip()]
                        total_req += len(TEMP_LADDER_ROLE3_K16)
                        total_ok += len(comps)
                        total_out_toks += sum(int((s.get("usage") or {}).get("completion_tokens") or 0) for s in samples)
                        rec = {
                            "prompt_id": pid,
                            "task_type": str(row.get("task_type") or "authoring"),
                            "store_kind": str(row.get("store_kind") or "equity_multi"),
                            "temperatures": TEMP_LADDER_ROLE3_K16,
                            "completions": comps,
                            "k_requested": len(TEMP_LADDER_ROLE3_K16),
                            "k_ok": len(comps),
                        }
                        rfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done_r3.add(pid)
                    rfh.flush()
                    if len(done_r3) % 24 == 0 or len(done_r3) == len(role3_rows):
                        el = time.time() - t0
                        tps = total_out_toks / max(1.0, el)
                        print(
                            f"  [role3] {len(done_r3)}/{len(role3_rows)} prompts | ok={total_ok}/{total_req} "
                            f"| {tps:.0f} out_tok/s | elapsed={el:.0f}s | est=${(el/3600)*ROLLOUT_HOURLY_USD:.2f}",
                            flush=True,
                        )
                        if len(done_r3) % 72 == 0:
                            volume.commit()
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
        server_log.close()

    print("=== [R4 ROLLOUTS 4/4] Committing volume & uploading rollouts to HF ===", flush=True)
    volume.commit()
    from huggingface_hub import HfApi

    api = HfApi()
    for lp, name in [(role3_out, "role3_k16.jsonl"), (guard_out, "guard_pe.jsonl")]:
        if lp.exists() and lp.stat().st_size > 0:
            api.upload_file(
                path_or_fileobj=str(lp),
                path_in_repo=f"{HF_OUT_PREFIX}/{name}",
                repo_id=DATASET_REPO,
                repo_type="dataset",
            )
            print(f"  ✓ Uploaded {name} ({lp.stat().st_size:,} bytes) -> {DATASET_REPO}/{HF_OUT_PREFIX}/{name}", flush=True)

    elapsed = round(time.time() - t0, 1)
    cost = round((elapsed / 3600.0) * ROLLOUT_HOURLY_USD, 4)
    summary = {
        "role3_done": len(done_r3),
        "role3_total": len(role3_rows),
        "guard_done": len(done_g),
        "guard_total": len(guard_rows),
        "total_ok": total_ok,
        "total_req": total_req,
        "total_out_tokens": total_out_toks,
        "stopped_early": stopped_early,
        "elapsed_sec": elapsed,
        "est_cost_usd": cost,
        "hf_prefix": f"{DATASET_REPO}/{HF_OUT_PREFIX}/",
    }
    print(f"[R4 ROLLOUTS DONE] {json.dumps(summary)}", flush=True)
    return summary


@app.local_entrypoint()
def main(force_merge: bool = False, skip_merge: bool = False, workers: int = 32) -> None:
    print("Preflight:", json.dumps(_preflight_local(), indent=2), flush=True)
    if skip_merge:
        m_res = {"reused": True, "skipped_locally": True, "elapsed_sec": 0.0, "cost_usd": 0.0}
    else:
        m_res = merge_r3_ckpt200_for_sglang.remote(force=force_merge)
    print("Merge result:", json.dumps(m_res, indent=2), flush=True)
    r_res = run_r4_sglang_rollouts.remote(workers=workers)
    print("Rollout result:", json.dumps(r_res, indent=2), flush=True)

    # Pull finished rollouts locally immediately for $0 CPU scoring
    from huggingface_hub import hf_hub_download

    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("role3_k16.jsonl", "guard_pe.jsonl"):
        p = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=f"{HF_OUT_PREFIX}/{name}",
            local_dir=str(LOCAL_OUT_DIR.parent.parent),
        )
        dst = LOCAL_OUT_DIR / name
        if Path(p).resolve() != dst.resolve():
            shutil.copy2(p, dst)
        print(f"Downloaded locally -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    total_usd = round(float(m_res.get("cost_usd", 0.0)) + float(r_res.get("est_cost_usd", 0.0)), 4)
    print(f"\n=== PHASE 1 COMPLETE | ACTUAL MODAL ESTIMATE: ${total_usd:.2f} ===", flush=True)
