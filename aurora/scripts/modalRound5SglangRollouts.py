#!/usr/bin/env python3
"""
Track A Round 5 — Fast On-Policy Rollouts from `round4_3role_v1/checkpoint-150` (r=64) on Modal 1x H200 via SGLang.

Reuses the ALREADY-MERGED & DTYPE-REPAIRED checkpoint `/mnt/halo/merged/round4_3role_v1_ckpt150_sglang`
on `halo-runs` ($0.00 merge cost!). Generates:
  - 90 Guard prompts (60 Planner x K=4 + 30 Executor x K=6 = 420 completions)
  - 260 fresh Universe-A daily Role-3 prompts x K=16 (T=0.70..1.08, 4,160 completions)
Streams incrementally to `halo-runs`, uploads to HF (`round5_v1/rollouts/r5_r4ckpt150_sglang/`),
and cleanly enforces a 56m soft deadline / 60m hard timeout ($5.88 cap).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "halo-competition")))
R5_DIR = ROOT / "data/round5"
ROLE3_PROMPTS_LOCAL = R5_DIR / "round5_role3_prompts_260.jsonl"
GUARD_PROMPTS_LOCAL = R5_DIR / "round5_guard_prompts_90.jsonl"

DATASET_REPO = "austin-starks/nexustrade-aurora-executor-v1"
HF_OUT_PREFIX = "round5_v1/rollouts/r5_r4ckpt150_sglang"

MERGED_VOL_DIR = "/mnt/halo/merged/round4_3role_v1_ckpt150_sglang"
ROLLOUT_VOL_DIR = "/mnt/halo/rollouts/r5_r4ckpt150_sglang"

SGLANG_IMG = "lmsysorg/sglang:inkling-2-mini"
ROLLOUT_TIMEOUT_SECS = 60 * 60
SOFT_DEADLINE_SECS = ROLLOUT_TIMEOUT_SECS - 240
ROLLOUT_HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 64, 2)  # $5.88/hr

TEMP_LADDER_ROLE3_K16 = [
    0.70, 0.72, 0.75, 0.78,
    0.80, 0.82, 0.85, 0.88,
    0.90, 0.92, 0.95, 0.98,
    1.00, 1.02, 1.05, 1.08,
]
TEMP_LADDER_PLANNER_K4 = [0.50, 0.70, 0.85, 1.00]
TEMP_LADDER_EXEC_K6 = [0.40, 0.55, 0.70, 0.85, 0.95, 1.05]

import modal

app = modal.App("aurora-tracka-round5-sglang-rollouts")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

if modal.is_local():
    assert ROLE3_PROMPTS_LOCAL.is_file() and GUARD_PROMPTS_LOCAL.is_file()
    sglang_rollout_image = (
        modal.Image.from_registry(SGLANG_IMG)
        .run_commands("python3 -c 'import huggingface_hub' 2>/dev/null || pip install -q --break-system-packages huggingface_hub")
        .env({"HF_HUB_DISABLE_XET": "1", "HF_HOME": "/mnt/halo/hf"})
        .add_local_file(str(ROLE3_PROMPTS_LOCAL), "/tmp/round5_role3_prompts_260.jsonl")
        .add_local_file(str(GUARD_PROMPTS_LOCAL), "/tmp/round5_guard_prompts_90.jsonl")
    )
else:
    sglang_rollout_image = modal.Image.from_registry(SGLANG_IMG)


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


@app.function(
    image=sglang_rollout_image,
    gpu="H200:1",
    cpu=8,
    memory=64 * 1024,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=ROLLOUT_TIMEOUT_SECS,
)
def run_r5_sglang_rollouts(workers: int = 32, base_seed: int = 2026120751) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    assert Path(MERGED_VOL_DIR).is_dir(), f"Missing cached merged dir {MERGED_VOL_DIR}"
    Path(ROLLOUT_VOL_DIR).mkdir(parents=True, exist_ok=True)

    print("=== [R5 ROLLOUTS 1/4] Staging cached R4 ckpt-150 SGLang checkpoint ===", flush=True)
    local_ckpt = Path("/tmp/r4_ckpt150_sglang")
    free_gb = shutil.disk_usage("/tmp").free / (1024 ** 3)
    if free_gb >= 65.0:
        t_cp = time.time()
        shutil.copytree(MERGED_VOL_DIR, local_ckpt, dirs_exist_ok=True)
        print(f"Copied merged ckpt to /tmp in {time.time() - t_cp:.1f}s", flush=True)
        model_path = str(local_ckpt)
    else:
        model_path = MERGED_VOL_DIR

    served = "aurora-r4-ckpt150"
    server_log = open("/tmp/sglang_r5.log", "wb")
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
        tail = Path("/tmp/sglang_r5.log").read_text(errors="ignore")[-4000:]
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
        raise RuntimeError(f"SGLang failed to boot:\n{tail}")
    print(f"SGLANG_R5_READY in {time.time() - t0:.1f}s", flush=True)

    role3_rows = [json.loads(l) for l in Path("/tmp/round5_role3_prompts_260.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    guard_rows = [json.loads(l) for l in Path("/tmp/round5_guard_prompts_90.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def _clean_msgs(row: Dict[str, Any]) -> List[Dict[str, str]]:
        if "messages" in row and row["messages"]:
            msgs = [dict(m) for m in row["messages"]]
            while msgs and msgs[-1].get("role") == "assistant":
                msgs.pop()
            return msgs
        return [{"role": "user", "content": str(row["prompt"])}]

    role3_out = Path(ROLLOUT_VOL_DIR) / "role3_k16.jsonl"
    guard_out = Path(ROLLOUT_VOL_DIR) / "guard_pe.jsonl"
    done_r3: set[str] = {str(json.loads(ln)["prompt_id"]) for ln in role3_out.read_text(encoding="utf-8").splitlines() if ln.strip()} if role3_out.exists() else set()
    done_g: set[str] = {str(json.loads(ln)["prompt_id"]) for ln in guard_out.read_text(encoding="utf-8").splitlines() if ln.strip()} if guard_out.exists() else set()

    total_ok, total_req, total_out_toks = 0, 0, 0
    stopped_early = False

    try:
        print("=== [R5 ROLLOUTS 2/4] 3-Role Smoke Verification ===", flush=True)
        for s_name, s_row in [
            ("role3", role3_rows[0]),
            ("planner", next(r for r in guard_rows if r["task_type"] == "planner_v1")),
            ("executor", next(r for r in guard_rows if r["task_type"] == "executor_guard")),
        ]:
            sm = _sglang_sample_one(base_url, served, _clean_msgs(s_row), temperature=0.0, top_p=1.0, max_tokens=512, seed=42)
            print(f"  smoke[{s_name}]: ok={sm['ok']} len={len(sm.get('content',''))} reason_len={len(sm.get('reasoning_content',''))} lat={sm['elapsed']}s", flush=True)
            assert sm["ok"] and len(sm.get("content", "").strip()) > 10 and not sm.get("reasoning_content", "").strip()

        print(f"=== [R5 ROLLOUTS 3/4] Generating Guard ({len(guard_rows) - len(done_g)}) + Role-3 ({len(role3_rows) - len(done_r3)} x K=16) ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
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
                    futs = [ex.submit(_sglang_sample_one, base_url, served, msgs, temperature=t, top_p=0.95, max_tokens=1024, seed=base_seed + gi * 31 + ki) for ki, t in enumerate(ladder)]
                    samples = [f.result() for f in futs]
                    comps = [s["content"] for s in samples if s["ok"] and s["content"].strip()]
                    total_req += len(ladder)
                    total_ok += len(comps)
                    total_out_toks += sum(int((s.get("usage") or {}).get("completion_tokens") or 0) for s in samples)
                    gfh.write(json.dumps({"prompt_id": pid, "task_type": tt, "temperatures": ladder, "completions": comps, "k_requested": len(ladder), "k_ok": len(comps)}, ensure_ascii=False) + "\n")
                    gfh.flush()
                    done_g.add(pid)
                    if len(done_g) % 30 == 0 or len(done_g) == len(guard_rows):
                        print(f"  [guard] {len(done_g)}/{len(guard_rows)} ({time.time()-t0:.0f}s)", flush=True)
            volume.commit()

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
                        futs = [ex.submit(_sglang_sample_one, base_url, served, msgs, temperature=t, top_p=0.95, max_tokens=2048, seed=base_seed + 100000 + ri * 31 + ki) for ki, t in enumerate(TEMP_LADDER_ROLE3_K16)]
                        fut_map.append((row, futs))
                    for row, futs in fut_map:
                        pid = str(row["prompt_id"])
                        samples = [f.result() for f in futs]
                        comps = [s["content"] for s in samples if s["ok"] and s["content"].strip()]
                        total_req += len(TEMP_LADDER_ROLE3_K16)
                        total_ok += len(comps)
                        total_out_toks += sum(int((s.get("usage") or {}).get("completion_tokens") or 0) for s in samples)
                        rfh.write(json.dumps({"prompt_id": pid, "task_type": str(row.get("task_type") or "authoring"), "store_kind": str(row.get("store_kind") or "equity_multi"), "temperatures": TEMP_LADDER_ROLE3_K16, "completions": comps, "k_requested": len(TEMP_LADDER_ROLE3_K16), "k_ok": len(comps)}, ensure_ascii=False) + "\n")
                        done_r3.add(pid)
                    rfh.flush()
                    if len(done_r3) % 24 == 0 or len(done_r3) == len(role3_rows):
                        el = time.time() - t0
                        print(f"  [role3] {len(done_r3)}/{len(role3_rows)} | ok={total_ok}/{total_req} | {total_out_toks/max(1.0,el):.0f} tok/s | {el:.0f}s | est=${(el/3600)*ROLLOUT_HOURLY_USD:.2f}", flush=True)
                        if len(done_r3) % 72 == 0:
                            volume.commit()
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
        server_log.close()

    print("=== [R5 ROLLOUTS 4/4] Committing volume & uploading to HF ===", flush=True)
    volume.commit()
    from huggingface_hub import HfApi

    api = HfApi()
    for lp, name in [(role3_out, "role3_k16.jsonl"), (guard_out, "guard_pe.jsonl")]:
        if lp.exists() and lp.stat().st_size > 0:
            api.upload_file(path_or_fileobj=str(lp), path_in_repo=f"{HF_OUT_PREFIX}/{name}", repo_id=DATASET_REPO, repo_type="dataset")
            print(f"  ✓ Uploaded {name} ({lp.stat().st_size:,} bytes)", flush=True)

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
    print(f"[R5 ROLLOUTS DONE] {json.dumps(summary)}", flush=True)
    return summary


@app.local_entrypoint()
def main(workers: int = 32) -> None:
    res = run_r5_sglang_rollouts.remote(workers=workers)
    print("R5 Rollout result:", json.dumps(res, indent=2), flush=True)
