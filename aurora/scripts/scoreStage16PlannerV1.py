#!/usr/bin/env python3
"""
Deterministic + Live `Aurora Plan Judge` Scorer for Stage-1.6 Role 1 (`NexusTrade Aurora Planner V1`).

Default mode (`$0` CPU, zero API calls):
  - Strict & fence-tolerant `AuroraPlannerOutput` JSON validity
  - Exact 6-key schema check + zero Executor key leakage
  - Crisp non-null `title` check
  - 100% live 89-tool catalog compliance across every numbered step
  - Terminal `finalAnswer` / `Create Report` check
  - Plan-length calibration overall, on short requests (gold <= 3 steps), and on deep requests (gold >= 6 steps)

Optional `--judge` mode (calls an external JSON plan-judge endpoint configured via `PLAN_JUDGE_API_BASE` and `PLAN_JUDGE_API_KEY`):
  - Evaluates candidate plans (and optionally recorded gold plans) with `--samples N` median aggregation
  - Drops parse failures & non-gradable sentinels (`label_status != 'gradable'`) identically to the production grader
  - Caches every judge result to JSONL so re-scoring costs `$0`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import statistics
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
STAGE16_DIR = ROOT / "data" / "stage16"
PLANNER_ASSETS = STAGE16_DIR / "aurora_planner_v1_assets.json"
DEFAULT_EVAL_JSONL = STAGE16_DIR / "planner_v1_eval_chrono.jsonl"

EXPECTED_KEYS = {
    "title",
    "plan",
    "keepExistingPlan",
    "maxIterations",
    "videoAuthoringIntent",
    "latestVideoChannel",
}
EXECUTOR_KEYS = {"actions", "command", "finalAnswer", "thought", "suggestedMessages"}
CONTROL_STEPS = {
    "finalAnswer",
    "createSubagent",
    "createSubagents",
    "waitForSubagents",
    "readAgents",
    "readRecentAgents",
    "searchAgents",
    "askUser",
    "stopAgents",
    "debateSubagents",
    "replan",
}
ENV_PATHS = [
    Path(os.environ.get("AURORA_ENV_FILE", ".env")),
    Path(os.environ.get("AURORA_ALT_ENV_FILE", ".env.local")),
]


def _load_live_allowed_steps(assets_path: Path = PLANNER_ASSETS) -> Set[str]:
    assets = json.loads(assets_path.read_text(encoding="utf-8"))
    cat_text = str(assets["resolved_contexts"]["app_catalog_nexustrade-planner-no-compute"])
    live_tools: Set[str] = set()
    for line in cat_text.splitlines():
        m = re.match(r"^- ([^:(]+?)(?:\s*\(agent-only\))?\s*:", line.strip())
        if m:
            live_tools.add(m.group(1).strip())
    return live_tools | CONTROL_STEPS


def _extract_step_tools(plan_txt: str) -> Tuple[List[str], List[str], List[str]]:
    step_lines = re.findall(r"(?m)^\s*\d+\.\s+(.+)$", plan_txt)
    tools: List[str] = []
    missing_bold_lines: List[str] = []
    for sl in step_lines:
        bolds = re.findall(r"\*\*([^*]+)\*\*", sl)
        if not bolds:
            missing_bold_lines.append(sl[:120])
        else:
            tools.append(bolds[0].strip().strip("`").strip(":"))
    return step_lines, tools, missing_bold_lines


def _parse_json_completion(raw: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    txt = str(raw or "").strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj, False
        except Exception:
            pass
    s, e = txt.find("{"), txt.rfind("}")
    if s >= 0 and e > s:
        try:
            obj = json.loads(txt[s : e + 1])
            if isinstance(obj, dict):
                return obj, False
        except Exception:
            pass
    return None, False


def _score_one_deterministic(completion: str, allowed_steps: Set[str]) -> Dict[str, Any]:
    obj, strict_raw_json = _parse_json_completion(completion)
    if obj is None:
        return {
            "json_valid": False,
            "strict_raw_json": False,
            "schema_exact": False,
            "zero_exec_leak": True,
            "title_ok": False,
            "title": None,
            "keep_existing_false": False,
            "n_steps": 0,
            "step_tools": [],
            "bad_tools": [],
            "catalog_valid": False,
            "terminal_ok": False,
            "all_hard_pass": False,
            "plan_text": "",
            "fail_reason": "json_parse_fail",
        }

    keys = set(obj.keys())
    schema_exact = keys == EXPECTED_KEYS
    zero_exec_leak = len(keys & EXECUTOR_KEYS) == 0
    title = obj.get("title")
    title_ok = (
        isinstance(title, str)
        and 4 <= len(title.strip()) <= 90
        and "\n" not in title
        and 2 <= len(title.strip().split()) <= 14
    )
    keep_existing_false = obj.get("keepExistingPlan") is False
    plan_txt = str(obj.get("plan") or "").strip()
    step_lines, stools, missing_bold = _extract_step_tools(plan_txt)
    bad_tools = [t for t in stools if t not in allowed_steps]
    catalog_valid = (len(step_lines) >= 2) and (len(missing_bold) == 0) and (len(bad_tools) == 0)
    terminal_ok = bool(stools) and (stools[-1] in ("finalAnswer", "Create Report"))
    all_hard_pass = (
        schema_exact
        and zero_exec_leak
        and title_ok
        and keep_existing_false
        and catalog_valid
        and terminal_ok
    )

    reasons = []
    if not schema_exact:
        reasons.append(f"bad_keys:{sorted(keys - EXPECTED_KEYS)}/{sorted(EXPECTED_KEYS - keys)}")
    if not zero_exec_leak:
        reasons.append(f"exec_leak:{sorted(keys & EXECUTOR_KEYS)}")
    if not title_ok:
        reasons.append(f"bad_title:{title!r}")
    if not keep_existing_false:
        reasons.append(f"keepExistingPlan={obj.get('keepExistingPlan')!r}")
    if len(step_lines) < 2:
        reasons.append(f"too_few_steps:{len(step_lines)}")
    if missing_bold:
        reasons.append(f"missing_bold_tool:{len(missing_bold)}")
    if bad_tools:
        reasons.append(f"non_catalog:{bad_tools[:4]}")
    if not terminal_ok:
        reasons.append(f"bad_terminal:{stools[-1] if stools else None}")

    return {
        "json_valid": True,
        "strict_raw_json": strict_raw_json,
        "schema_exact": schema_exact,
        "zero_exec_leak": zero_exec_leak,
        "title_ok": title_ok,
        "title": title,
        "keep_existing_false": keep_existing_false,
        "n_steps": len(step_lines),
        "step_tools": stools,
        "bad_tools": bad_tools,
        "catalog_valid": catalog_valid,
        "terminal_ok": terminal_ok,
        "all_hard_pass": all_hard_pass,
        "plan_text": plan_txt,
        "fail_reason": "; ".join(reasons) if reasons else None,
    }


def _load_judge_api_key() -> str:
    for k in ("PLAN_JUDGE_API_KEY", "JUDGE_API_KEY"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    for ep in ENV_PATHS:
        if not ep.exists():
            continue
        for line in ep.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() in ("PLAN_JUDGE_API_KEY", "JUDGE_API_KEY"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("Missing PLAN_JUDGE_API_KEY environment variable")


def _format_judge_input(eval_row: Dict[str, Any], plan_text: str) -> str:
    user_turns = []
    for m in eval_row["messages"][1:-1]:
        if m.get("role") == "user":
            txt = str(m.get("content") or "").split("\n\n[Aurora Planner note")[0].strip()
            if txt:
                user_turns.append(txt)
    turns_str = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(user_turns))
    return f"## USER TURNS\n{turns_str}\n\n## ROUTER DECISION\naction: agent\n\n## PLAN\n{plan_text}"


def _call_aurora_plan_judge_once(api_key: str, content: str, model: Optional[str] = None) -> Dict[str, Any]:
    """Call external plan judge endpoint via PLAN_JUDGE_API_BASE."""
    base = os.environ.get("PLAN_JUDGE_API_BASE", "").rstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "NexusTrade-Halo-PlanJudge/1.0",
    }
    body: Dict[str, Any] = {
        "promptName": "Aurora Plan Judge",
        "messages": [{"sender": "User", "content": content}],
        "forceJSON": True,
        "includeUsage": True,
    }
    if model:
        body["model"] = model
    req = urllib.request.Request(
        f"{base}/prompt/chat/async",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        start_resp = json.loads(resp.read().decode("utf-8"))
    sid = start_resp.get("sendingMessageId")
    if not sid:
        raise RuntimeError(f"No sendingMessageId returned: {start_resp}")

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 180:
        time.sleep(1.5)
        preq = urllib.request.Request(f"{base}/prompt/chat/async/{sid}", headers=headers, method="GET")
        with urllib.request.urlopen(preq, timeout=30) as resp:
            status = json.loads(resp.read().decode("utf-8"))
        st = str(status.get("status") or "").lower()
        if st in ("completed", "done", "succeeded", "success") or status.get("messages"):
            msgs = status.get("messages") or (status.get("result") or {}).get("messages") or []
            last = msgs[-1] if msgs else {}
            data = last.get("data") if isinstance(last, dict) else {}
            if not isinstance(data, dict) or not data:
                try:
                    data = json.loads(str(last.get("content") or "{}"))
                except Exception:
                    data = {}
            usage = status.get("usage") or (status.get("result") or {}).get("usage") or {}
            raw_v = data.get("value")
            val = float(raw_v) if isinstance(raw_v, (int, float)) and 0.0 <= float(raw_v) <= 1.0 else None
            label_status = str(data.get("label_status") or "gradable")
            return {
                "value": val,
                "label_status": label_status,
                "rule": data.get("rule"),
                "explanation": data.get("explanation"),
                "cost_usd": float(usage.get("costUsd") or 0.0),
            }
        if st in ("failed", "error"):
            raise RuntimeError(f"Aurora Plan Judge failed: {status}")
    raise TimeoutError(f"Aurora Plan Judge poll timeout for {sid}")


def _judge_plan_median(
    api_key: str,
    eval_row: Dict[str, Any],
    plan_text: str,
    samples: int,
    model: Optional[str],
) -> Dict[str, Any]:
    content = _format_judge_input(eval_row, plan_text)
    sample_res = []
    for _ in range(samples):
        try:
            sample_res.append(_call_aurora_plan_judge_once(api_key, content, model=model))
        except Exception as exc:
            sample_res.append({"value": None, "label_status": "error", "cost_usd": 0.0, "error": str(exc)[:160]})
    answered = [r for r in sample_res if isinstance(r.get("value"), (int, float))]
    gradable = [r for r in answered if r.get("label_status") == "gradable"]
    cost_usd = sum(float(r.get("cost_usd") or 0.0) for r in sample_res)
    if not gradable:
        return {
            "value": None,
            "mean": None,
            "samples": [],
            "label_status": answered[0]["label_status"] if answered else "parse_error",
            "cost_usd": cost_usd,
        }
    vals = sorted(float(r["value"]) for r in gradable)
    mid = len(vals) // 2
    med = vals[mid - 1] if len(vals) % 2 == 0 else vals[mid]
    return {
        "value": med,
        "mean": sum(vals) / len(vals),
        "samples": vals,
        "label_status": "gradable",
        "rule": gradable[0].get("rule"),
        "explanation": gradable[0].get("explanation"),
        "cost_usd": cost_usd,
    }


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100.0 * num / max(1, den):.1f}%)"


def _quantiles(vals: List[int]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0}
    sv = sorted(vals)
    return {
        "mean": round(sum(sv) / len(sv), 2),
        "p10": sv[max(0, int(0.10 * (len(sv) - 1)))],
        "p50": statistics.median(sv),
        "p90": sv[min(len(sv) - 1, int(0.90 * (len(sv) - 1)))],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL with rowId + completion")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_JSONL)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--judge", action="store_true", help="Run external Aurora Plan Judge endpoint (requires PLAN_JUDGE_API_BASE and PLAN_JUDGE_API_KEY)")
    parser.add_argument("--judge-gold", action="store_true", help="Also judge recorded gold plans for paired comparison")
    parser.add_argument("--judge-samples", type=int, default=3)
    parser.add_argument("--judge-model", default=None, help="Optional AiModel override (default: prompt's live default)")
    parser.add_argument("--judge-cache", type=Path, default=STAGE16_DIR / "aurora_plan_judge_cache.jsonl")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    allowed_steps = _load_live_allowed_steps()
    eval_rows = {
        r["rowId"]: r for r in (json.loads(l) for l in args.eval_file.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    pred_rows = [json.loads(l) for l in args.predictions.read_text(encoding="utf-8").splitlines() if l.strip()]

    scored: List[Dict[str, Any]] = []
    short_pred_steps: List[int] = []
    deep_pred_steps: List[int] = []
    all_pred_steps: List[int] = []
    all_gold_steps: List[int] = []
    bad_tool_counter: Counter[str] = Counter()

    for pr in pred_rows:
        rid = str(pr.get("rowId") or pr.get("id") or "")
        er = eval_rows.get(rid)
        if er is None:
            continue
        res = _score_one_deterministic(str(pr.get("completion") or ""), allowed_steps)
        gold_steps = len(er.get("gold_step_tools") or [])
        all_gold_steps.append(gold_steps)
        if res["n_steps"] > 0:
            all_pred_steps.append(res["n_steps"])
            if gold_steps <= 3:
                short_pred_steps.append(res["n_steps"])
            elif gold_steps >= 6:
                deep_pred_steps.append(res["n_steps"])
        for bt in res["bad_tools"]:
            bad_tool_counter[bt] += 1
        scored.append({"rowId": rid, "gold_steps": gold_steps, "tags": er.get("tags") or [], **res})

    n = len(scored)
    summary: Dict[str, Any] = {
        "predictions_file": str(args.predictions),
        "eval_file": str(args.eval_file),
        "n_evaluated": n,
        "deterministic": {
            "json_valid": _pct(sum(r["json_valid"] for r in scored), n),
            "strict_raw_json": _pct(sum(r["strict_raw_json"] for r in scored), n),
            "schema_exact": _pct(sum(r["schema_exact"] for r in scored), n),
            "zero_exec_key_leak": _pct(sum(r["zero_exec_leak"] for r in scored), n),
            "crisp_non_null_title": _pct(sum(r["title_ok"] for r in scored), n),
            "keep_existing_plan_false": _pct(sum(r["keep_existing_false"] for r in scored), n),
            "catalog_valid_100pct": _pct(sum(r["catalog_valid"] for r in scored), n),
            "ends_in_terminal": _pct(sum(r["terminal_ok"] for r in scored), n),
            "all_hard_gates_pass": _pct(sum(r["all_hard_pass"] for r in scored), n),
            "pred_steps": _quantiles(all_pred_steps),
            "gold_steps": _quantiles(all_gold_steps),
            "short_request_pred_steps": {
                "n": len(short_pred_steps),
                **_quantiles(short_pred_steps),
                "le_4_steps": _pct(sum(s <= 4 for s in short_pred_steps), len(short_pred_steps)),
            },
            "deep_request_pred_steps": {
                "n": len(deep_pred_steps),
                **_quantiles(deep_pred_steps),
                "ge_5_steps": _pct(sum(s >= 5 for s in deep_pred_steps), len(deep_pred_steps)),
            },
            "top_non_catalog_tools": bad_tool_counter.most_common(10),
        },
        "sample_failures": [
            {"rowId": r["rowId"], "fail_reason": r["fail_reason"]}
            for r in scored
            if not r["all_hard_pass"]
        ][:15],
    }

    if args.judge:
        api_key = _load_judge_api_key()
        cache: Dict[str, Dict[str, Any]] = {}
        if args.judge_cache.exists():
            for l in args.judge_cache.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    c = json.loads(l)
                    if c.get("cache_key"):
                        cache[c["cache_key"]] = c

        def _ckey(rid: str, arm: str, plan_txt: str) -> str:
            h = hashlib.sha256(f"{rid}|{arm}|{args.judge_samples}|{args.judge_model}|{plan_txt}".encode()).hexdigest()[:20]
            return h

        jobs: List[Tuple[str, str, Dict[str, Any], str, str]] = []
        for r in scored:
            er = eval_rows[r["rowId"]]
            if r["plan_text"]:
                ck = _ckey(r["rowId"], "pred", r["plan_text"])
                if ck not in cache:
                    jobs.append((ck, "pred", er, r["plan_text"], r["rowId"]))
            if args.judge_gold and er.get("gold_plan"):
                ckg = _ckey(r["rowId"], "gold", er["gold_plan"])
                if ckg not in cache:
                    jobs.append((ckg, "gold", er, er["gold_plan"], r["rowId"]))

        if jobs:
            print(f"Running Aurora Plan Judge on {len(jobs)} uncached plans (samples={args.judge_samples})...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(_judge_plan_median, api_key, er, ptxt, args.judge_samples, args.judge_model): (ck, arm, rid)
                    for ck, arm, er, ptxt, rid in jobs
                }
                with args.judge_cache.open("a", encoding="utf-8") as cf:
                    for fut in concurrent.futures.as_completed(futs):
                        ck, arm, rid = futs[fut]
                        jres = fut.result()
                        rec = {"cache_key": ck, "rowId": rid, "arm": arm, **jres}
                        cache[ck] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()

        pred_vals: List[float] = []
        gold_vals: List[float] = []
        paired_wins = paired_ties = paired_losses = 0
        tot_cost = 0.0
        for r in scored:
            er = eval_rows[r["rowId"]]
            pv = None
            if r["plan_text"]:
                c = cache.get(_ckey(r["rowId"], "pred", r["plan_text"]))
                if c:
                    tot_cost += float(c.get("cost_usd") or 0.0)
                    if isinstance(c.get("value"), (int, float)):
                        pv = float(c["value"])
                        pred_vals.append(pv)
            gv = None
            if args.judge_gold and er.get("gold_plan"):
                cg = cache.get(_ckey(r["rowId"], "gold", er["gold_plan"]))
                if cg:
                    tot_cost += float(cg.get("cost_usd") or 0.0)
                    if isinstance(cg.get("value"), (int, float)):
                        gv = float(cg["value"])
                        gold_vals.append(gv)
            if pv is not None and gv is not None:
                if pv > gv + 1e-6:
                    paired_wins += 1
                elif gv > pv + 1e-6:
                    paired_losses += 1
                else:
                    paired_ties += 1

        def _band_summary(vals: List[float]) -> Dict[str, Any]:
            if not vals:
                return {"n_gradable": 0}
            return {
                "n_gradable": len(vals),
                "mean_of_medians": round(sum(vals) / len(vals), 4),
                "good_ge_08": _pct(sum(v >= 0.8 for v in vals), len(vals)),
                "repair_04_06": _pct(sum(0.2 < v < 0.8 for v in vals), len(vals)),
                "bad_le_02": _pct(sum(v <= 0.2 for v in vals), len(vals)),
            }

        summary["aurora_plan_judge"] = {
            "samples_per_plan": args.judge_samples,
            "model": args.judge_model or "prompt_default",
            "total_cost_usd": round(tot_cost, 4),
            "pred": _band_summary(pred_vals),
            "gold": _band_summary(gold_vals) if args.judge_gold else None,
            "paired_vs_gold": (
                {"wins": paired_wins, "ties": paired_ties, "losses": paired_losses}
                if args.judge_gold
                else None
            ),
        }

    print(json.dumps(summary, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
