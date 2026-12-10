#!/usr/bin/env python3
"""
Track A Round 4 — Fast SGLang Gate Eval (and Optional One-Shot Blind Test-C Eval) on Modal 1x H200.

Merges a composed LoRA checkpoint (`austin-starks/aurora-inkling-round4-grpo/round4_3role_v1/<ckpt>`)
into cached `Inkling-2-Mini@fcd43a42` on `halo-runs` (~3m), repairs BF16/F32 control tensors for SGLang,
and serves all requested suites in ~4-5m (~$0.90 total) — 100% compatible with `scoreStage15GateEval.py`
and `scoreStage16PlannerV1.py`.

Blind Test-C guard: `test_universe_c` is EXCLUDED by default and only runs when explicitly passed in `--suites`.

Dry-run ($0):
  AURORA_DRY_RUN=1 python3 aurora/scripts/modalRound4SglangEval.py
"""
from __future__ import annotations

import concurrent.futures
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
DATA = COMP_ROOT / "data"
FIX_SCRIPT = COMP_ROOT / "aurora_pro/infra/fix_inkling_bf16_for_sglang.py"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
PINNED_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEFAULT_ADAPTER_REPO = "austin-starks/aurora-inkling-round4-grpo"
DEFAULT_ADAPTER_SUBDIR = "round4_3role_v1/final"
DEFAULT_RUN_TAG = "round4_3role_v1_final"
DEFAULT_SUITES = "dev_universe_b_t0,constraint_eval_30,sampled_t070_constraints,exec48,planner_chrono_39"

HALO_IMG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SGLANG_IMG = "lmsysorg/sglang:inkling-2-mini"
MERGE_HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 96, 2)
EVAL_HOURLY_USD = round(4.9896 + 0.04716 * 8 + 0.007992 * 64, 2)

SUITE_FILES = {
    "dev_universe_b_t0": DATA / "round2/round2_eval_dev_universe_b_v2.jsonl",
    "constraint_eval_30": DATA / "eval/constraint_obedience_eval_30.jsonl",
    "r2_train_for_canary": DATA / "round2/round2_train_prompts_v2.jsonl",
    "bakeoff": DATA / "releases/2026-12-01-v6/public/test_bakeoff.jsonl",
    "chrono": DATA / "releases/2026-12-01-v6/public/test_chrono.jsonl",
    "planner_chrono_39": DATA / "stage16/planner_v1_eval_chrono.jsonl",
    "authoring_eval_100": DATA / "eval/authoring_eval_100.jsonl",
    "test_universe_c": DATA / "round2/round2_eval_test_universe_c_pit2024_v2.jsonl",
}

DRY_RUN = os.environ.get("AURORA_DRY_RUN", "0") == "1"


def _preflight() -> Dict[str, Any]:
    assert FIX_SCRIPT.is_file()
    for k, p in SUITE_FILES.items():
        assert p.is_file(), f"Missing eval file {k}: {p}"
    return {
        "mode": "DRY_RUN_NO_GPU" if DRY_RUN else "LIVE_MODAL_R4_EVAL",
        "defaultSuites": DEFAULT_SUITES.split(","),
        "blindTestCIncludedByDefault": False,
        "mergeHourlyUsd": MERGE_HOURLY_USD,
        "evalHourlyUsd": EVAL_HOURLY_USD,
        "estTotalUsd": round(0.08 * MERGE_HOURLY_USD + 0.14 * EVAL_HOURLY_USD, 2),
        "hardCapUsd": round(0.25 * MERGE_HOURLY_USD + 0.45 * EVAL_HOURLY_USD, 2),
    }


if DRY_RUN:
    print(json.dumps(_preflight(), indent=2))
    raise SystemExit(0)

import modal

app = modal.App("aurora-tracka-round4-sglang-eval")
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
    )
    for _k, _p in SUITE_FILES.items():
        sglang_eval_image = sglang_eval_image.add_local_file(str(_p), f"/tmp/eval_inputs/{_k}.jsonl")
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
def merge_adapter_for_sglang(adapter_repo: str, adapter_subdir: str, merged_name: str, force: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    out_dir = Path("/mnt/halo/merged") / merged_name
    marker = out_dir / "_READY_SGLANG.json"
    if marker.exists() and not force:
        return {"reused": True, "merged_dir": str(out_dir), "elapsed_sec": round(time.time() - t0, 1), "cost_usd": 0.01}

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import torch
    from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
    from halo.model_loading.tokenizer_setup import load_processing_class
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    adapter_root = Path(
        snapshot_download(
            repo_id=adapter_repo,
            repo_type="model",
            allow_patterns=[f"{adapter_subdir}/*"],
            local_dir="/tmp/eval_adapter",
        )
    )
    adapter_dir = adapter_root / adapter_subdir
    assert (adapter_dir / "adapter_model.safetensors").exists(), f"Missing adapter: {adapter_dir}"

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

    stage = Path("/tmp/eval_merged_stage")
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
    # Also demote any stray non-control F32 tensors (e.g. k_sconv.weight) to BF16 for strict SGLang inkling2.py parity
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
    marker.write_text(json.dumps({"adapter": f"{adapter_repo}/{adapter_subdir}", "merged_name": merged_name}, indent=2), encoding="utf-8")
    volume.commit()
    elapsed = round(time.time() - t0, 1)
    return {"reused": False, "merged_dir": str(out_dir), "elapsed_sec": elapsed, "cost_usd": round((elapsed / 3600) * MERGE_HOURLY_USD, 4)}


def _sglang_call(base_url: str, model: str, messages: List[Dict[str, str]], temperature: float, max_tokens: int, seed: int) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "top_p": 0.95 if temperature > 1e-6 else 1.0,
        "max_tokens": int(max_tokens),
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
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            return str(msg.get("content") or "")
        except Exception:
            if attempt == 2:
                return ""
            time.sleep(2.0)
    return ""


@app.function(
    image=sglang_eval_image,
    gpu="H200:1",
    cpu=8,
    memory=64 * 1024,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,
)
def run_sglang_eval_suites(
    merged_dir: str,
    run_tag: str,
    suites_csv: str,
    upload_repo: str = DEFAULT_ADAPTER_REPO,
    seed: int = 42,
    workers: int = 16,
) -> Dict[str, Any]:
    t0 = time.time()
    volume.reload()
    suite_set = {s.strip() for s in suites_csv.split(",") if s.strip()}

    local_ckpt = Path("/tmp/eval_sglang_ckpt")
    free_gb = shutil.disk_usage("/tmp").free / (1024 ** 3)
    if free_gb >= 65.0:
        shutil.copytree(merged_dir, local_ckpt, dirs_exist_ok=True)
        model_path = str(local_ckpt)
    else:
        model_path = merged_dir

    served = f"aurora-{run_tag}"
    server_log = open("/tmp/sglang_eval.log", "wb")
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
        tail = Path("/tmp/sglang_eval.log").read_text(errors="ignore")[-4000:]
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
        raise RuntimeError(f"SGLang eval server failed to boot:\n{tail}")
    print(f"SGLANG_EVAL_READY in {time.time() - t0:.1f}s", flush=True)

    def _load(name: str) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in Path(f"/tmp/eval_inputs/{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def _strip_asst(msgs: List[Dict[str, str]]) -> List[Dict[str, str]]:
        out = [dict(m) for m in msgs]
        while out and out[-1].get("role") == "assistant":
            out.pop()
        return out

    outputs_by_suite: Dict[str, str] = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            def _run_batch(convs: List[List[Dict[str, str]]], temp: float, max_tok: int) -> List[str]:
                futs = [ex.submit(_sglang_call, base_url, served, c, temp, max_tok, seed + i) for i, c in enumerate(convs)]
                return [f.result() for f in futs]

            if "dev_universe_b_t0" in suite_set:
                rows = _load("dev_universe_b_t0")
                outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], 0.0, 2048)
                recs = [{"prompt_id": r["prompt_id"], "task_type": r.get("task_type"), "suite": "dev_universe_b_t0", "temperature": 0.0, "completion": c} for r, c in zip(rows, outs)]
                outputs_by_suite["dev_universe_b_t0"] = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n"
                print(f"  done dev_universe_b_t0 ({len(recs)}) at {time.time()-t0:.0f}s", flush=True)

            if "constraint_eval_30" in suite_set:
                rows = _load("constraint_eval_30")
                outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], 0.0, 2048)
                recs = [{"id": r.get("id") or r.get("prompt_id"), "suite": "constraint_eval_30", "temperature": 0.0, "completion": c} for r, c in zip(rows, outs)]
                outputs_by_suite["constraint_eval_30"] = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n"
                print(f"  done constraint_eval_30 ({len(recs)}) at {time.time()-t0:.0f}s", flush=True)

            if "sampled_t070_constraints" in suite_set:
                r2_tr = _load("r2_train_for_canary")
                dev_b = _load("dev_universe_b_t0")
                c_s0 = [r for i, r in enumerate(r2_tr) if (i % 8 == 0) and r.get("task_type") == "constraint"]
                c_db = [r for r in dev_b if r.get("task_type") == "constraint"]
                comb = [("canary_s0", r) for r in c_s0] + [("dev_b", r) for r in c_db]
                outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for _, r in comb], 0.70, 2048)
                recs = [{"prompt_id": r["prompt_id"], "source_split": sp, "task_type": "constraint", "suite": "sampled_t070_constraints", "temperature": 0.7, "completion": c} for (sp, r), c in zip(comb, outs)]
                outputs_by_suite["sampled_t070_constraints"] = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n"
                print(f"  done sampled_t070_constraints ({len(recs)}) at {time.time()-t0:.0f}s", flush=True)

            if "exec48" in suite_set:
                rows = _load("bakeoff") + _load("chrono")[:24]
                outs = _run_batch([_strip_asst(r["messages"]) for r in rows], 0.0, 1536)
                recs = [{"rowId": r.get("rowId"), "suite": "exec48", "temperature": 0.0, "completion": c} for r, c in zip(rows, outs)]
                outputs_by_suite["exec48"] = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n"
                print(f"  done exec48 ({len(recs)}) at {time.time()-t0:.0f}s", flush=True)

            if "planner_chrono_39" in suite_set:
                rows = _load("planner_chrono_39")
                outs = _run_batch([_strip_asst(r["messages"]) for r in rows], 0.0, 1024)
                recs = [{"rowId": r.get("rowId"), "ep_id": r.get("ep_id"), "suite": "planner_chrono_39", "temperature": 0.0, "completion": c} for r, c in zip(rows, outs)]
                outputs_by_suite["planner_chrono_39"] = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n"
                print(f"  done planner_chrono_39 ({len(recs)}) at {time.time()-t0:.0f}s", flush=True)

            if "authoring_eval_100" in suite_set:
                rows = _load("authoring_eval_100")
                outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], 0.0, 2048)
                recs = [{"id": r.get("id") or r.get("prompt_id"), "suite": "authoring_eval_100", "temperature": 0.0, "completion": c} for r, c in zip(rows, outs)]
                outputs_by_suite["authoring_eval_100"] = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n"
                print(f"  done authoring_eval_100 ({len(recs)}) at {time.time()-t0:.0f}s", flush=True)

            if "test_universe_c" in suite_set:
                rows = _load("test_universe_c")
                outs = _run_batch([[{"role": "user", "content": r["prompt"]}] for r in rows], 0.0, 2048)
                recs = [{"prompt_id": r["prompt_id"], "task_type": r.get("task_type"), "suite": "test_universe_c", "temperature": 0.0, "seed": seed, "completion": c} for r, c in zip(rows, outs)]
                outputs_by_suite["test_universe_c"] = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n"
                print(f"  done test_universe_c ({len(recs)}) at {time.time()-t0:.0f}s", flush=True)
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
        server_log.close()

    # Also upload backup to HF model repo
    from huggingface_hub import HfApi

    api = HfApi()
    tmp_out = Path("/tmp/eval_upload")
    tmp_out.mkdir(parents=True, exist_ok=True)
    for sname, content in outputs_by_suite.items():
        fp = tmp_out / f"{run_tag}_{sname}.jsonl"
        fp.write_text(content, encoding="utf-8")
        api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"{run_tag}_gate_eval/{fp.name}", repo_id=upload_repo, repo_type="model")

    elapsed = round(time.time() - t0, 1)
    return {"outputs": outputs_by_suite, "elapsed_sec": elapsed, "cost_usd": round((elapsed / 3600) * EVAL_HOURLY_USD, 4)}


@app.local_entrypoint()
def main(
    adapter_repo: str = DEFAULT_ADAPTER_REPO,
    adapter_subdir: str = DEFAULT_ADAPTER_SUBDIR,
    run_tag: str = DEFAULT_RUN_TAG,
    suites: str = DEFAULT_SUITES,
    out_dir: str = str(DATA / "stage16/gate_eval_r4_3role_v1"),
    seed: int = 42,
    force_merge: bool = False,
) -> None:
    merged_name = f"{run_tag}_sglang"
    m_res = merge_adapter_for_sglang.remote(adapter_repo=adapter_repo, adapter_subdir=adapter_subdir, merged_name=merged_name, force=force_merge)
    print("Merge:", json.dumps(m_res, indent=2), flush=True)
    e_res = run_sglang_eval_suites.remote(merged_dir=m_res["merged_dir"], run_tag=run_tag, suites_csv=suites, upload_repo=adapter_repo, seed=seed)

    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for sname, txt in e_res["outputs"].items():
        fp = dst_dir / f"{run_tag}_{sname}.jsonl"
        fp.write_text(txt, encoding="utf-8")
        print(f"Saved locally -> {fp} ({len(txt):,} bytes)", flush=True)
    tot = round(float(m_res["cost_usd"]) + float(e_res["cost_usd"]), 4)
    print(f"=== EVAL DONE ({run_tag}) | elapsed={m_res['elapsed_sec'] + e_res['elapsed_sec']:.1f}s | est_cost=${tot:.2f} ===", flush=True)
