#!/usr/bin/env python3
"""
Exact apples-to-apples Stage-1 SFT validation loss at Step 0 (Base Inkling-2-Mini)
and Step 700 (checkpoint-700) using Halo 1.3.0's own SFT data pipeline & DistributedSFTTrainer.

Evaluates the exact 1,279-row held-out validation split (`val.jsonl` + `val_counterfactuals.jsonl`)
with the exact Stage-1 SFT config (`max_length=12288`, `packing=True`,
`train_on_completions_only=True`, `train_on_last_assistant_only=True`,
`assistant_message_template="<|message_model|>"`, `pad_token="<|endoftext|>"`).

Outputs & uploads `eval_probe/stage1_val_endpoints.json` to the adapter HF repo.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import yaml
from datasets import DatasetDict, concatenate_datasets, load_dataset
from huggingface_hub import HfApi
from peft import PeftModel

# Add Halo repo root (/workspace inside public.ecr.aws/whitecircle/halo:hopper-1.3.0)
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")
if "/workspace/scripts/training" not in sys.path:
    sys.path.insert(0, "/workspace/scripts/training")

from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.sources.loading import load_datasets_auto
from halo.entrypoints.data_setup import (
    apply_vision_options,
    disable_trl_dataset_prep,
    load_script_datasets,
    resolve_vlm_run,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    plan_row_attention,
)
from halo.entrypoints.script import (
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    with_distributed_teardown,
)
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.runtime.collectives import barrier
from halo.trainers.sft import DistributedSFTTrainer

# Reuse Halo's exact text-data preparation function from scripts/training/sft.py
import sft as halo_sft


MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DATA_MOUNT = Path("/mnt/eval_repo")
ADAPTER_DIR = Path("/mnt/model_repo/checkpoint-700")
ADAPTER_REPO = "austin-starks/aurora-inkling-stage1-sft"


def _build_val_dataset_dict(work_dir: Path) -> Path:
    ds_dir = work_dir / "aurora_v6_1_val_dict"
    val_main_p = DATA_MOUNT / "val.jsonl"
    val_cf_p = DATA_MOUNT / "val_counterfactuals.jsonl"
    assert val_main_p.exists(), f"Missing {val_main_p}"
    assert val_cf_p.exists(), f"Missing {val_cf_p}"

    def _keep_messages(ds):
        drop_cols = [c for c in ds.column_names if c != "messages"]
        return ds.remove_columns(drop_cols) if drop_cols else ds

    val_main = _keep_messages(load_dataset("json", data_files=str(val_main_p), split="train"))
    val_cf = _keep_messages(load_dataset("json", data_files=str(val_cf_p), split="train"))
    val_ds = concatenate_datasets([val_main, val_cf])
    assert len(val_ds) == 1279, f"Expected 1,279 val rows, got {len(val_ds)}"

    # Small dummy train split (never trained on) so Halo's DatasetDict(train, test) loader works identically
    train_stub = val_ds.select(range(4))
    ds_dict = DatasetDict({"train": train_stub, "test": val_ds})
    ds_dict.save_to_disk(str(ds_dir))
    print(f"[VAL-ENDPOINTS] Prepared DatasetDict: test={len(val_ds)} (main={len(val_main)}, cf={len(val_cf)})", flush=True)
    return ds_dir


def main() -> None:
    t_start = time.time()
    work_dir = Path("/tmp/stage1_val_endpoints")
    work_dir.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    ds_dir = _build_val_dataset_dict(work_dir)
    out_dir = work_dir / "trainer_out"
    cfg: Dict[str, Any] = {
        "model_name_or_path": MODEL_ID,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": False,
        "dataset": [str(ds_dir)],
        "conversation_field": "messages",
        "assistant_message_template": "<|message_model|>",
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "packing": True,
        "max_length": 12288,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "output_dir": str(out_dir),
        "eval_strategy": "no",
        "save_strategy": "no",
        "logging_steps": 5,
        "report_to": "none",
        "dataset_num_proc": 8,
        "seed": 42,
    }
    cfg_path = work_dir / "val_eval_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Point Halo's arg parser at our exact YAML config (matching scripts/training/sft.py lines 295-369)
    sys.argv = ["hfStage1ValEndpoints.py", str(cfg_path)]
    args, sft_config, model_config, dist_args = parse_script_args(
        SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )

    checkpoint_config, is_vlm_checkpoint = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    sinks_policy = SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks)
    attn_default = plan_row_attention(
        model_config,
        sft_config,
        packing=sft_config.packing,
        sinks_policy=sinks_policy,
        padding_free=sft_config.padding_free,
        checkpoint_config=checkpoint_config,
        init_from_scratch=dist_args.init_from_scratch,
    ).attn_default

    context = init_training_script(
        args,
        sft_config,
        model_config,
        dist_args,
        script_prefix=f"sft{'-vlm' if is_vlm_checkpoint and not args.text_only_model else ''}",
        trainer_cls=DistributedSFTTrainer,
        supports_init_from_scratch=True,
    )
    parallelism_config = context.parallelism_config

    (ds, is_preprocessed), dataset_presharded = load_script_datasets(
        args, parallelism_config, loader=load_datasets_auto, conversation_field=args.conversation_field
    )
    is_vlm = resolve_vlm_run(
        args, model_config, ds, text_only_model=args.text_only_model, vlm_checkpoint=is_vlm_checkpoint
    )

    policy = load_policy_model(
        context,
        sft_config,
        model_config,
        args,
        vlm_run=is_vlm,
        attn_default=attn_default,
        init_from_scratch=False,
        mtp_head=args.mtp_head_request,
    )
    base_model = policy.model
    tokenizer = apply_max_length(sft_config, args, base_model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)
    apply_vision_options(args, base_model, model_config, processing_class, is_vlm=is_vlm)
    log_model_info(base_model, tokenizer)

    train_dataset, eval_dataset, _gen_dataset, collator = halo_sft._prepare_text_data(
        ds,
        None,
        args,
        sft_config,
        model_config,
        processing_class,
        tokenizer,
        parallelism_config,
        base_model.config,
        base_model.generation_config,
    )
    print(
        f"[VAL-ENDPOINTS] Tokenized & packed eval_dataset ready: {len(eval_dataset)} packed sequences "
        f"(elapsed {time.time() - t_start:.1f}s)",
        flush=True,
    )

    assert ADAPTER_DIR.exists(), f"Missing adapter dir: {ADAPTER_DIR}"
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.eval()

    disable_trl_dataset_prep(sft_config)
    barrier()

    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=None,
        data_collator=collator,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )

    results: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "adapter_repo": ADAPTER_REPO,
        "adapter_checkpoint": "checkpoint-700",
        "val_rows": 1279,
        "packed_eval_sequences": len(eval_dataset),
        "config": {
            "max_length": 12288,
            "packing": True,
            "train_on_completions_only": True,
            "train_on_last_assistant_only": True,
            "assistant_message_template": "<|message_model|>",
            "pad_token": "<|endoftext|>",
        },
        "points": {},
    }

    # Pass 1: Step 0 (Base Inkling-2-Mini, adapter disabled)
    print("\n[VAL-ENDPOINTS 1/2] Evaluating Step 0 (Base Inkling-2-Mini)...", flush=True)
    t0 = time.time()
    with trainer.model.disable_adapter():
        m0 = trainer.evaluate()
    m0["wall_sec"] = round(time.time() - t0, 2)
    results["points"]["step_0"] = m0
    print(f"[VAL-ENDPOINTS 1/2] Step 0 DONE: {json.dumps(m0, indent=2)}", flush=True)

    # Checkpoint incremental upload immediately so Step 0 is never lost
    out_json = work_dir / "stage1_val_endpoints.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    HfApi().upload_file(
        path_or_fileobj=str(out_json),
        path_in_repo="eval_probe/stage1_val_endpoints.json",
        repo_id=ADAPTER_REPO,
        repo_type="model",
    )

    # Pass 2: Step 700 (Stage-1 SFT checkpoint-700, adapter enabled)
    print("\n[VAL-ENDPOINTS 2/2] Evaluating Step 700 (Stage-1 SFT checkpoint-700)...", flush=True)
    t1 = time.time()
    m700 = trainer.evaluate()
    m700["wall_sec"] = round(time.time() - t1, 2)
    results["points"]["step_700"] = m700
    results["total_wall_sec"] = round(time.time() - t_start, 2)
    print(f"[VAL-ENDPOINTS 2/2] Step 700 DONE: {json.dumps(m700, indent=2)}", flush=True)

    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    HfApi().upload_file(
        path_or_fileobj=str(out_json),
        path_in_repo="eval_probe/stage1_val_endpoints.json",
        repo_id=ADAPTER_REPO,
        repo_type="model",
    )
    print(f"\n[VAL-ENDPOINTS] ALL DONE in {results['total_wall_sec']}s! Uploaded eval_probe/stage1_val_endpoints.json", flush=True)


if __name__ == "__main__":
    with_distributed_teardown(main)()
