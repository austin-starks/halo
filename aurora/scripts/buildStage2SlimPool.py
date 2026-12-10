#!/usr/bin/env python3
"""
Build slimmed, audited 374-prompt Stage-2 Offline GRPO pool (`stage2_authoring_374.jsonl`):
  - 350 Universe-A `sdk_authoring` prompts (260 Daily T1-T3 + 90 1-Min M_T1-M_T3, <=1,560 tok)
  - 24 shortest stratified `executor_guard` turns from `train.jsonl` (<=25,200 chars / ~<=7,000 tok,
    18 actions + 6 finalAnswer, unique episodes, zero overlap with val/test_bakeoff/test_chrono)
  - Drops unproven 75 `corpus_alpha_rank` multiple-choice prompts and 75 bloated 10k-tok Executor turns.
"""
from __future__ import annotations

import json
import random
import os
from pathlib import Path

ROOT = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data")))


def main() -> int:
    old_rows = [
        json.loads(line)
        for line in (ROOT / "stage2/stage2_authoring_500.jsonl").read_text().splitlines()
        if line.strip()
    ]
    sdk_rows = [r for r in old_rows if r["task_type"] == "sdk_authoring"]
    assert len(sdk_rows) == 350, f"Expected 350 SDK rows, got {len(sdk_rows)}"

    rel = ROOT / "releases/2026-12-01-v6/public"
    forbidden_eps: set[str] = set()
    forbidden_rows: set[str] = set()
    for fn in ("test_bakeoff.jsonl", "test_chrono.jsonl", "val.jsonl", "val_counterfactuals.jsonl"):
        for line in (rel / fn).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("episodeId"):
                forbidden_eps.add(str(row["episodeId"]))
            if row.get("rowId"):
                forbidden_rows.add(str(row["rowId"]))

    train_rows = [
        json.loads(line)
        for line in (rel / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    cands_act, cands_fin = [], []
    for row in train_rows:
        ep = str(row.get("episodeId") or "")
        rid = str(row.get("rowId") or "")
        if ep in forbidden_eps or rid in forbidden_rows:
            continue
        msgs = row["messages"][:-1]
        chars = sum(len(str(m.get("content", ""))) for m in msgs)
        if chars > 27000:
            continue
        gold_asst = row["messages"][-1]["content"]
        try:
            obj = json.loads(gold_asst)
        except Exception:
            continue
        has_acts = isinstance(obj.get("actions"), list) and len(obj["actions"]) > 0
        has_fin = isinstance(obj.get("finalAnswer"), str) and bool(obj["finalAnswer"].strip())
        if has_acts == has_fin:
            continue
        gold_tools = sorted(
            {
                a["tool"].strip()
                for a in (obj.get("actions") or [])
                if isinstance(a, dict) and isinstance(a.get("tool"), str)
            }
        )
        entry = {
            "prompt_id": f"exec_short_{rid}",
            "task_type": "executor_guard",
            "episodeId": ep,
            "rowId": rid,
            "messages": msgs,
            "gold_assistant": gold_asst,
            "idsInPrefix": row.get("idsInPrefix") or [],
            "goldKind": "actions" if has_acts else "finalAnswer",
            "goldTools": gold_tools,
            "prompt_chars": chars,
        }
        if has_acts:
            cands_act.append(entry)
        else:
            cands_fin.append(entry)

    rng = random.Random(42)
    rng.shuffle(cands_act)
    rng.shuffle(cands_fin)
    cands_act.sort(key=lambda x: x["prompt_chars"])
    cands_fin.sort(key=lambda x: x["prompt_chars"])

    picked = []
    used_eps: set[str] = set()
    for pool, target in ((cands_act, 18), (cands_fin, 6)):
        cnt = 0
        for item in pool:
            ep = item["episodeId"]
            if ep and ep in used_eps:
                continue
            picked.append(item)
            if ep:
                used_eps.add(ep)
            cnt += 1
            if cnt >= target:
                break

    assert len(picked) == 24, f"Expected 24 short exec guards, got {len(picked)}"
    min_c = min(x["prompt_chars"] for x in picked)
    max_c = max(x["prompt_chars"] for x in picked)
    n_act = sum(1 for x in picked if x["goldKind"] == "actions")
    n_fin = sum(1 for x in picked if x["goldKind"] == "finalAnswer")
    print(f"Picked 24 short exec guards: chars {min_c}..{max_c}, actions={n_act}, finalAnswer={n_fin}")

    out_rows = sdk_rows + picked
    out_path = ROOT / "stage2/stage2_authoring_374.jsonl"
    with out_path.open("w") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(out_rows)} rows -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    for s in range(8):
        sh = [r for i, r in enumerate(out_rows) if i % 8 == s]
        n_sdk = sum(1 for r in sh if r["task_type"] == "sdk_authoring")
        n_ex = sum(1 for r in sh if r["task_type"] == "executor_guard")
        print(f"  shard {s}: {n_sdk} SDK (x8={n_sdk * 8}) + {n_ex} Exec (x4={n_ex * 4}) = {n_sdk * 8 + n_ex * 4} completions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
