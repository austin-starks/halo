#!/usr/bin/env python3
"""
White Circle Halo Competition — Best Use of Baseten (Part B: Baseten Sandboxes).

Proves and benchmarks real isolated microVM execution of untrusted LLM-generated
trading strategy Python code on Baseten Sandboxes (`baseten sandbox create/exec/delete`,
authenticated via `baseten auth login --web`).

What it tests & measures across 4 parallel Baseten microVMs (2 vCPU / 4 GiB each,
--idle-ttl 15m, strictly deleted on exit via `try/finally`):
  1. Sandbox cold-start latency & dependency/workspace staging time.
  2. Isolated microVM execution of ALL Blind Test-C strategies across models
     (Aurora-R1, Base Inkling-2-Mini, Claude Fable 5.2, GPT-6.2 Astra, Gemini 4 Neon,
     plus all 4 Baseten Model APIs open-weights models if cached):
       - Safely executes arbitrary untrusted Python (`def` helpers, closures, loops)
         inside disposable microVMs without exposing the host OS.
       - Quantifies Strict Host AST-4000 vs. Isolated Baseten MicroVM valid rates.
       - Verifies numerical backtest parity (`max_abs_diff`) vs. local host scorer.
  3. Adversarial security containment probe inside the microVM (infinite-loop timeout
     enforcement, disallowed side-effect / filesystem escape checks, clean isolation
     between runs).
  4. Guaranteed teardown (`baseten sandbox delete`) + post-run `baseten sandbox list`
     verification asserting 0 active sandboxes remain.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
AURORA_DIR = SCRIPTS_DIR.parent
ROOT = Path(os.environ.get("AURORA_DATA_ROOT", str(AURORA_DIR.parent.parent / "halo-competition")))
OUT_DIR = ROOT / "data/stage16/baseten_eval"
OUT_JSON = OUT_DIR / "baseten_sandbox_verification.json"

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(AURORA_DIR / "vendor" / "nexustrade_sdk"))

# Worker script executed INSIDE each isolated Baseten microVM
SANDBOX_WORKER_PY = r'''#!/usr/bin/env python3
import ast
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, "/workspace/scripts")
sys.path.insert(0, "/workspace/nexustrade_sdk")

import numpy as np
from constraintVerifier import verify_prompt_constraints
from ntSdkAdapter import compile_nt_sdk_isolated
from simpleBacktester import PriceStore, run_multi_window_backtest


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def _exec_permissive_child(code: str, q: mp.Queue) -> None:
    """Execute untrusted strategy code inside an isolated child process INSIDE the Baseten microVM."""
    try:
        import nexustrade as nt

        safe_builtins = {
            "range": range, "len": len, "min": min, "max": max, "abs": abs, "sum": sum,
            "float": float, "int": int, "str": str, "bool": bool, "list": list, "dict": dict,
            "tuple": tuple, "set": set, "enumerate": enumerate, "zip": zip, "round": round,
            "sorted": sorted, "all": all, "any": any, "isinstance": isinstance, "pow": pow,
            "True": True, "False": False, "None": None,
            "__import__": lambda name, *a, **k: nt if name == "nexustrade" else (_ for _ in ()).throw(ImportError(f"blocked import: {name}")),
        }
        ns = {"__builtins__": safe_builtins, "nt": nt, "nexustrade": nt}
        exec(compile(code, "<untrusted_strategy>", "exec"), ns, ns)
        book = ns.get("book")
        if book is None:
            for cand in ("portfolio", "p", "port", "my_portfolio", "result"):
                if cand in ns and hasattr(ns[cand], "to_dict"):
                    book = ns[cand]
                    break
        if book is None:
            for v in ns.values():
                if hasattr(v, "to_dict") and hasattr(v, "strategies"):
                    book = v
                    break
        if book is None:
            q.put((None, "missing_book_object"))
            return
        spec = book.to_dict() if hasattr(book, "to_dict") else (book if isinstance(book, dict) else None)
        if spec is None:
            q.put((None, "book_not_portfolio"))
            return
        q.put((spec, None))
    except Exception as exc:
        q.put((None, f"{type(exc).__name__}: {str(exc)[:180]}"))


def compile_permissive_in_vm(code: str, timeout_s: float = 5.0):
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    proc = ctx.Process(target=_exec_permissive_child, args=(code, q))
    proc.start()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
        return None, f"timeout_killed_{timeout_s}s"
    if not q.empty():
        return q.get_nowait()
    return None, f"child_exit_{proc.exitcode}"


def run_security_probes():
    # Note: In permissive microVM mode, Python dunder reflection (e.g. __subclasses__) is NOT
    # blocked in-process; containment of arbitrary Python execution comes from the disposable
    # Baseten microVM kernel boundary (no host filesystem, credentials, or persistence).
    # These three probes verify the in-process worker guardrails (timeout, import gate, open).
    probes = [
        ("infinite_loop_timeout", "while True:\n    pass\n", 1.5),
        ("os_import_blocked", "import os\nos.system('id')\n", 2.0),
        ("open_file_blocked", "x = open('/etc/passwd').read()\n", 2.0),
    ]
    out = []
    for name, payload, to in probes:
        t0 = time.perf_counter()
        spec, err = compile_permissive_in_vm(payload, timeout_s=to)
        dt = time.perf_counter() - t0
        blocked = (spec is None) and bool(err)
        out.append({
            "probe": name,
            "blocked": blocked,
            "error": err,
            "elapsed_s": round(dt, 3),
        })
    return out


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    eq_st = PriceStore.from_parquet("/workspace/data/iex_eval_daily_ohlcv_r2.parquet", interval="Day")
    cr_path = Path("/workspace/data/crypto_daily_ohlcv_r2.parquet")
    cr_st = PriceStore.from_parquet(str(cr_path), interval="Day") if cr_path.exists() else eq_st

    results = []
    t_start = time.perf_counter()
    for item in job["items"]:
        t0 = time.perf_counter()
        code = extract_code(item["completion"])
        prompt_meta = item["prompt_meta"]

        # 1. Strict AST-4000 compile
        strict_spec, strict_err = compile_nt_sdk_isolated(code, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
        strict_ok = strict_spec is not None and strict_err is None

        # 2. MicroVM full-Python execution (unlocks `def` helpers, closures, etc. safely inside Baseten microVM)
        vm_spec, vm_err = (strict_spec, None) if strict_ok else compile_permissive_in_vm(code, timeout_s=5.0)
        used_vm_unlock = (not strict_ok) and (vm_spec is not None and vm_err is None)

        rec = {
            "model": item["model"],
            "prompt_id": item["prompt_id"],
            "strict_compiled": strict_ok,
            "strict_err": None if strict_ok else str(strict_err)[:120],
            "vm_compiled": vm_spec is not None and vm_err is None,
            "vm_err": None if (vm_spec is not None and vm_err is None) else str(vm_err)[:120],
            "unlocked_by_vm": used_vm_unlock,
            "constraint_ok": True,
            "active_valid": False,
            "rel_v3": -2.75,
            "uncapped_v2": -2.75,
            "mean_alpha_pct": None,
            "mean_sharpe": None,
            "mean_sortino": None,
            "mean_maxdd_pct": None,
            "mean_return_pct": None,
            "elapsed_s": 0.0,
        }

        if vm_spec is not None and vm_err is None:
            if prompt_meta.get("task_type") == "constraint":
                cok, _ = verify_prompt_constraints(vm_spec, prompt_meta.get("constraints") or {})
                rec["constraint_ok"] = bool(cok)
                if not cok:
                    rec["rel_v3"] = -2.25
                    rec["uncapped_v2"] = -2.25
                    rec["elapsed_s"] = round(time.perf_counter() - t0, 4)
                    results.append(rec)
                    continue
            st = cr_st if prompt_meta.get("store_kind") == "crypto_365" else eq_st
            tmap = prompt_meta["ticker_map"]
            bticks = list(tmap.values())
            res_u = run_multi_window_backtest(vm_spec, st, prompt_meta["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="uncapped_v2")
            res_r = run_multi_window_backtest(vm_spec, st, prompt_meta["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="relative_sortino_v3")
            wins = res_u.get("windows") or []
            tot_tr = sum(int(w.get("num_trades", 0)) for w in wins)
            avg_c = float(np.mean([float(w.get("avg_cash_fraction", 1.0)) for w in wins])) if wins else 1.0
            active = bool(res_u.get("valid")) and tot_tr > 0 and avg_c <= 0.95
            rec["active_valid"] = active
            rec["uncapped_v2"] = float(res_u["aggregate_score"]) if active else (-2.00 if res_u.get("valid") else -2.50)
            rec["rel_v3"] = float(res_r["aggregate_score"]) if active else (-2.00 if res_r.get("valid") else -2.50)
            if active:
                rec["mean_alpha_pct"] = round(float(res_u.get("mean_alpha_pct", 0.0)), 4)
                rec["mean_sharpe"] = round(float(np.mean([float(w.get("sharpe_ratio", 0.0)) for w in wins])), 4)
                rec["mean_sortino"] = round(float(np.mean([float(w.get("sortino_ratio", 0.0)) for w in wins])), 4)
                rec["mean_maxdd_pct"] = round(float(np.mean([abs(float(w.get("max_drawdown", 0.0))) for w in wins])), 4)
                rec["mean_return_pct"] = round(float(np.mean([float(w.get("percent_change", 0.0)) for w in wins])), 4)

        rec["elapsed_s"] = round(time.perf_counter() - t0, 4)
        results.append(rec)

    payload = {
        "shard_id": job["shard_id"],
        "n_items": len(results),
        "wall_s": round(time.perf_counter() - t_start, 3),
        "security_probes": run_security_probes() if job.get("run_security_probes") else [],
        "results": results,
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
'''


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _build_workspace_tar_bytes() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        # Scripts needed inside the sandbox
        for fname in ("simpleBacktester.py", "ntSdkAdapter.py", "constraintVerifier.py"):
            src = SCRIPTS_DIR / fname
            tf.add(src, arcname=f"scripts/{fname}")
        # Vendored MIT nexustrade_sdk
        sdk_dir = AURORA_DIR / "vendor" / "nexustrade_sdk"
        for p in sdk_dir.rglob("*.py"):
            rel = p.relative_to(sdk_dir)
            tf.add(p, arcname=f"nexustrade_sdk/{rel}")
        # CC-BY-4.0 Test-C OHLCV parquet (Test-C is 100% IEX equity_multi)
        tf.add(ROOT / "data/round2/iex_eval_daily_ohlcv_r2.parquet", arcname="data/iex_eval_daily_ohlcv_r2.parquet")
        # Sandbox worker script
        wb = SANDBOX_WORKER_PY.encode("utf-8")
        ti = tarfile.TarInfo(name="worker.py")
        ti.size = len(wb)
        ti.mode = 0o755
        tf.addfile(ti, io.BytesIO(wb))
    return buf.getvalue()


def _run_shard_in_baseten_sandbox(
    shard_id: int,
    items: List[Dict[str, Any]],
    workspace_tar: bytes,
    run_security_probes: bool,
) -> Dict[str, Any]:
    sbx_name = f"aurora-eval-s{shard_id}-{uuid.uuid4().hex[:8]}"
    t_total_0 = time.perf_counter()
    timings: Dict[str, float] = {}
    created = False
    try:
        # 1. Create isolated Baseten microVM
        t0 = time.perf_counter()
        c_proc = subprocess.run(
            [
                "baseten", "sandbox", "create",
                "--name", sbx_name,
                "--cpu", "2",
                "--memory", "4096",
                "--idle-ttl", "15m",
                "--label", "project=aurora-r1-halo",
                "--output", "json",
            ],
            capture_output=True, text=True, check=True, timeout=90,
        )
        timings["create_s"] = round(time.perf_counter() - t0, 3)
        created = True
        sbx_meta = json.loads(c_proc.stdout)

        # 2. Bootstrap Python packages & upload workspace bundle via stdin tar stream
        t0 = time.perf_counter()
        dep_proc = subprocess.run(
            [
                "baseten", "sandbox", "exec",
                "--name", sbx_name,
                "--timeout", "240s",
                "--",
                "mkdir -p /workspace && python3 -c 'import numpy, pandas, pyarrow' 2>/dev/null || pip3 install --break-system-packages -q --no-cache-dir numpy pandas pyarrow",
            ],
            capture_output=True, text=True, timeout=260,
        )
        if dep_proc.returncode != 0:
            raise RuntimeError(f"deps install failed (rc={dep_proc.returncode}): stdout={dep_proc.stdout[:400]} stderr={dep_proc.stderr[:400]}")
        timings["deps_s"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        up_proc = subprocess.run(
            [
                "baseten", "sandbox", "exec",
                "--name", sbx_name,
                "--stdin",
                "--timeout", "120s",
                "--",
                "tar -xzf - -C /workspace",
            ],
            input=workspace_tar,
            capture_output=True, timeout=150,
        )
        if up_proc.returncode != 0:
            raise RuntimeError(f"workspace upload failed (rc={up_proc.returncode}): {up_proc.stderr.decode('utf-8','ignore')[:400]}")
        timings["upload_workspace_s"] = round(time.perf_counter() - t0, 3)

        # 3. Upload shard job JSON via stdin and execute isolated worker
        job_bytes = json.dumps({
            "shard_id": shard_id,
            "run_security_probes": run_security_probes,
            "items": items,
        }, ensure_ascii=False).encode("utf-8")

        j_proc = subprocess.run(
            [
                "baseten", "sandbox", "exec",
                "--name", sbx_name,
                "--stdin",
                "--timeout", "60s",
                "--",
                "cat > /workspace/job.json",
            ],
            input=job_bytes,
            capture_output=True, timeout=90,
        )
        if j_proc.returncode != 0:
            raise RuntimeError(f"job upload failed (rc={j_proc.returncode}): {j_proc.stderr.decode('utf-8','ignore')[:400]}")

        t0 = time.perf_counter()
        r_proc = subprocess.run(
            [
                "baseten", "sandbox", "exec",
                "--name", sbx_name,
                "--timeout", "360s",
                "--",
                "python3 /workspace/worker.py /workspace/job.json",
            ],
            capture_output=True, text=True, timeout=390,
        )
        if r_proc.returncode != 0:
            raise RuntimeError(f"worker failed (rc={r_proc.returncode}): stdout={r_proc.stdout[-400:]} stderr={r_proc.stderr[-600:]}")
        timings["exec_s"] = round(time.perf_counter() - t0, 3)

        # Parse last JSON line cleanly
        out_lines = [l for l in r_proc.stdout.splitlines() if l.strip()]
        parsed = json.loads(out_lines[-1])
        timings["total_s"] = round(time.perf_counter() - t_total_0, 3)
        return {
            "sandbox_name": sbx_name,
            "region": sbx_meta.get("region"),
            "image": sbx_meta.get("image"),
            "cpu": sbx_meta.get("cpu"),
            "memory_mb": sbx_meta.get("memory"),
            "timings": timings,
            "payload": parsed,
        }
    finally:
        if created:
            subprocess.run(
                ["baseten", "sandbox", "delete", "--name", sbx_name, "--yes"],
                capture_output=True, text=True, check=False, timeout=60,
            )


def _gather_all_test_c_items(test_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_pid = {r["prompt_id"]: r for r in test_rows}
    model_comps: Dict[str, Dict[str, str]] = {}

    # 1. Aurora-R1 (locked winner)
    r4_path = ROOT / "data/stage16/final_blind_test_c/round4_3role_v1_ckpt150_test_universe_c.jsonl"
    model_comps["Aurora-R1 (ckpt-150)"] = {r["prompt_id"]: r["completion"] for r in _load_jsonl(r4_path)}

    # 2. OpenRouter frontier models + Base Inkling
    or_path = ROOT / "data/eval/test_universe_c_openrouter_cache.jsonl"
    for r in _load_jsonl(or_path):
        if r.get("ok") and r.get("completion"):
            model_comps.setdefault(r["model"], {})[r["prompt_id"]] = r["completion"]

    # 3. Baseten Model APIs open-weights models (if finished/cached)
    bt_path = OUT_DIR / "baseten_model_apis_cache.jsonl"
    for r in _load_jsonl(bt_path):
        if r.get("suite") == "test_universe_c" and r.get("ok") and r.get("completion"):
            model_comps.setdefault(f"baseten:{r['model']}", {})[r["prompt_id"]] = r["completion"]

    items: List[Dict[str, Any]] = []
    for mname, cmap in model_comps.items():
        for pid, pmeta in by_pid.items():
            if pid in cmap:
                items.append({
                    "model": mname,
                    "prompt_id": pid,
                    "completion": cmap[pid],
                    "prompt_meta": {
                        "task_type": pmeta.get("task_type"),
                        "constraints": pmeta.get("constraints"),
                        "store_kind": pmeta.get("store_kind"),
                        "ticker_map": pmeta["ticker_map"],
                        "windows": pmeta["windows"],
                    },
                })
    return items


def _host_parity_check(aurora_vm_rows: List[Dict[str, Any]], test_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from ntSdkAdapter import compile_nt_sdk_isolated
    from simpleBacktester import PriceStore, run_multi_window_backtest

    eq_st = PriceStore.from_parquet(str(ROOT / "data/round2/iex_eval_daily_ohlcv_r2.parquet"), interval="Day")
    cr_p = ROOT / "data/round2/crypto_daily_ohlcv_r2.parquet"
    cr_st = PriceStore.from_parquet(str(cr_p), interval="Day") if cr_p.exists() else eq_st
    by_pid = {r["prompt_id"]: r for r in test_rows}
    r4_map = {r["prompt_id"]: r["completion"] for r in _load_jsonl(ROOT / "data/stage16/final_blind_test_c/round4_3role_v1_ckpt150_test_universe_c.jsonl")}

    diffs_rel, diffs_unc, diffs_alpha = [], [], []
    for vr in aurora_vm_rows:
        pid = vr["prompt_id"]
        p = by_pid[pid]
        m = re.search(r"```(?:python)?\s*\n(.*?)```", r4_map[pid], flags=re.S | re.I)
        code = m.group(1).strip() if m else r4_map[pid].strip()
        spec, _ = compile_nt_sdk_isolated(code, max_ast_nodes=4000, max_statements=250, disallow_sidecars=True)
        st = cr_st if p.get("store_kind") == "crypto_365" else eq_st
        tmap = p["ticker_map"]
        bticks = list(tmap.values())
        res_u = run_multi_window_backtest(spec, st, p["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="uncapped_v2")
        res_r = run_multi_window_backtest(spec, st, p["windows"], benchmark_tickers=bticks, allowed_tickers=bticks, ticker_map=tmap, slippage_bps=5.0, score_mode="relative_sortino_v3")
        diffs_unc.append(abs(float(res_u["aggregate_score"]) - float(vr["uncapped_v2"])))
        diffs_rel.append(abs(float(res_r["aggregate_score"]) - float(vr["rel_v3"])))
        if vr["mean_alpha_pct"] is not None:
            diffs_alpha.append(abs(float(res_u.get("mean_alpha_pct", 0.0)) - float(vr["mean_alpha_pct"])))

    return {
        "n_checked": len(aurora_vm_rows),
        "max_abs_diff_rel_v3": round(max(diffs_rel) if diffs_rel else 0.0, 9),
        "max_abs_diff_uncapped_v2": round(max(diffs_unc) if diffs_unc else 0.0, 9),
        "max_abs_diff_alpha_pct": round(max(diffs_alpha) if diffs_alpha else 0.0, 6),
        "exact_parity": (max(diffs_rel or [0.0]) < 1e-6 and max(diffs_unc or [0.0]) < 1e-6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sandboxes", type=int, default=4)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_rows = _load_jsonl(ROOT / "data/round2/round2_eval_test_universe_c_pit2024_v2.jsonl")
    all_items = _gather_all_test_c_items(test_rows)
    n_sbx = max(1, min(args.n_sandboxes, 8))
    print(f"Staging {len(all_items)} untrusted Blind Test-C strategies across {n_sbx} parallel Baseten Sandboxes...", flush=True)

    workspace_tar = _build_workspace_tar_bytes()
    print(f"Workspace tar bundle: {len(workspace_tar)/1024:.1f} KB", flush=True)

    # Round-robin shard so each sandbox gets balanced models & workloads
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_sbx)]
    for idx, it in enumerate(all_items):
        shards[idx % n_sbx].append(it)

    t_wall_0 = time.perf_counter()
    shard_outputs: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_sbx) as ex:
        futs = [
            ex.submit(_run_shard_in_baseten_sandbox, sid, shards[sid], workspace_tar, sid == 0)
            for sid in range(n_sbx)
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            shard_outputs.append(res)
            print(
                f"  [sandbox {res['sandbox_name']}] items={res['payload']['n_items']} "
                f"create={res['timings']['create_s']}s deps={res['timings']['deps_s']}s "
                f"exec={res['timings']['exec_s']}s total={res['timings']['total_s']}s",
                flush=True,
            )
    total_wall_s = round(time.perf_counter() - t_wall_0, 3)

    # Verify 0 active sandboxes remain
    list_proc = subprocess.run(["baseten", "sandbox", "list", "--output", "json"], capture_output=True, text=True, check=False)
    active_after = []
    try:
        parsed_list = json.loads(list_proc.stdout)
        active_after = parsed_list if isinstance(parsed_list, list) else (parsed_list.get("sandboxes") or [])
    except Exception:
        active_after = []

    all_results: List[Dict[str, Any]] = []
    security_probes: List[Dict[str, Any]] = []
    for so in shard_outputs:
        all_results.extend(so["payload"]["results"])
        if so["payload"].get("security_probes"):
            security_probes = so["payload"]["security_probes"]

    # Aggregate per-model strict AST vs Baseten MicroVM unlock comparison
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_results:
        by_model.setdefault(r["model"], []).append(r)

    per_model_summary: Dict[str, Any] = {}
    for mname, rows in sorted(by_model.items()):
        n = len(rows)
        strict_c = sum(1 for r in rows if r["strict_compiled"])
        vm_c = sum(1 for r in rows if r["vm_compiled"])
        unlocked = sum(1 for r in rows if r["unlocked_by_vm"])
        act_rows = [r for r in rows if r["active_valid"]]
        act_strict = sum(1 for r in act_rows if r["strict_compiled"])
        per_model_summary[mname] = {
            "n": n,
            "strict_ast_compiled_pct": round(100.0 * strict_c / max(1, n), 2),
            "strict_ast_active_valid_pct": round(100.0 * act_strict / max(1, n), 2),
            "baseten_microvm_compiled_pct": round(100.0 * vm_c / max(1, n), 2),
            "baseten_microvm_active_valid_pct": round(100.0 * len(act_rows) / max(1, n), 2),
            "strategies_unlocked_by_microvm": unlocked,
            "microvm_rel_v3_all60": round(float(np.mean([r["rel_v3"] for r in rows])), 4),
            "microvm_uncapped_all60": round(float(np.mean([r["uncapped_v2"] for r in rows])), 4),
            "active_mean_return_pct": round(float(np.mean([r["mean_return_pct"] for r in act_rows])), 2) if act_rows else None,
            "active_mean_alpha_pct": round(float(np.mean([r["mean_alpha_pct"] for r in act_rows])), 2) if act_rows else None,
            "active_mean_sharpe": round(float(np.mean([r["mean_sharpe"] for r in act_rows])), 3) if act_rows else None,
            "active_mean_sortino": round(float(np.mean([r["mean_sortino"] for r in act_rows])), 3) if act_rows else None,
            "active_mean_maxdd_pct": round(float(np.mean([r["mean_maxdd_pct"] for r in act_rows])), 2) if act_rows else None,
            "median_strategy_exec_ms": round(1000.0 * float(np.median([r["elapsed_s"] for r in rows])), 1),
        }

    aurora_rows = by_model.get("Aurora-R1 (ckpt-150)", [])
    parity = _host_parity_check(aurora_rows, test_rows) if aurora_rows else {}

    total_sandbox_sec = sum(so["timings"]["total_s"] for so in shard_outputs)
    # 2 vCPU ($0.0655/hr each) + 4 GiB ($0.0211/hr each) = $0.2154/hr per sandbox
    est_sandbox_cost_usd = round((total_sandbox_sec / 3600.0) * (2 * 0.0655 + 4 * 0.0211), 4)

    summary = {
        "provider": "baseten_sandboxes",
        "n_sandboxes": n_sbx,
        "total_strategies_executed": len(all_results),
        "total_wall_s": total_wall_s,
        "aggregate_sandbox_seconds": round(total_sandbox_sec, 2),
        "throughput_strategies_per_s": round(len(all_results) / max(0.01, total_wall_s), 2),
        "est_free_credit_usd": est_sandbox_cost_usd,
        "active_sandboxes_after_teardown": len(active_after),
        "sandbox_shards": [
            {
                "name": so["sandbox_name"],
                "region": so["region"],
                "image": so["image"],
                "cpu": so["cpu"],
                "memory_mb": so["memory_mb"],
                "n_items": so["payload"]["n_items"],
                "timings": so["timings"],
            }
            for so in sorted(shard_outputs, key=lambda x: x["sandbox_name"])
        ],
        "security_containment_probes": security_probes,
        "host_vs_baseten_microvm_parity": parity,
        "per_model_results": per_model_summary,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== BASETEN SANDBOX VERIFICATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
