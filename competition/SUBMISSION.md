# Aurora-R1 (`ft-inkling`, Halo Competition)

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `baseten`, `nebius`, `openrouter`, `lovable`
- Team lead: `@austin-starks`
- Branch of the public fork that holds the final code: `work`

## What changed and why

**Aurora-R1** post-trains `thinkingmachines/Inkling-2-Mini` (`$0.025/$0.10` OpenRouter floor across 7 providers up to `$0.15/$0.60`; self-hosted adapter) with **Halo 1.3.0** multi-stage SFT (`r=16`) and three iterative rounds of Offline GRPO (Rounds 2 to 4 composed into a single `61.8 MB` `r=64`, `alpha=128` LoRA adapter at `austin-starks/Aurora-R1`, `max_err=3.73e-09`) so one compact model serves all three NexusTrade trading roles at `reasoning_effort=none`: Planner, Tool Executor, and Strategy Author. Round 5 (`r=80`) plateaued on held-out Universe-B, locking Round-4 `checkpoint-150` before evaluating Blind Test-C.

## Result

Headline metric: **Blind Test-C active valid strategies** climbed from **`73.33%`** (Base Inkling-2-Mini) to **`100.0%`** (Aurora-R1) across `n=60` blind ticker-masked prompts (`48` unseen Universe-C stocks, `2024-07-01` to `2026-11-24`, `5 bps` next-open fills, 3-arg `BollingerBand` shim; all `540` strategies across 9 models executed with full Python in 4 Baseten Sandbox microVMs in `42.7s`, `$0.0099`, `0.0` parity diff on `n=60`; verified identical across `3` deterministic `T=0` H200 SGLang repeats, seeds `42`/`43`/`44`, `3.2` to `4.7 min` warm).

| Suite / Metric | Base Inkling | Aurora-R1 | 9-Model / 10-Model Context |
|---|---:|---:|---|
| Blind Test-C Active Valid (All-60) | `73.33%` | **`100.0%`** | Ties Fable, Neon, DeepSeek (`100.0%`); Astra `78.3%` |
| Blind Test-C `rel_v3` (All-60) | `-0.8016` | **`-0.2044`** | Ties Fable (`-0.2058`, `p=0.96`), Neon (`-0.2482`, `p=0.28`); DeepSeek `-0.3083` (`p=0.050`) |
| Blind Test-C **Clean-44** (`0` verbatim) | `-0.805` | **`-0.205`** | `#1` (`44/44`); ties Fable (`-0.2070`, `p=0.94`), Neon (`-0.2194`, `p=0.74`), DeepSeek (`-0.2601`, `p=0.36`) |
| Blind Test-C **Clean-42** (`0` Jaccard `>=0.70`) | `-0.8487` | **`-0.2168`** | `42/42`; ties Neon (`-0.2046`, `p=0.79`), Fable (`-0.2157`, `p=0.98`), DeepSeek (`-0.2672`, `p=0.41`) |
| Blind Test-C `uncapped_v2` (All-60) | `-0.7231` | `-0.1005` | Fable leads (`-0.0696`) |
| Role-2 Executor `exec48` Raw / Non-Im | `90.86%` / `95.59%` | **`95.7%` / `97.81%`** | `#1` of 10 (Nemotron `92.81%`, Neon `91.95%`, Opus 5.5 `88.02%`, Fable `85.97%`, Astra `84.56%`) |
| Role-1 Planner `planner_chrono_39` | `0.0%` | **`97.44%`** | `0/39` base vs. `38/39` Aurora-R1 |
| Role-3 `authoring_eval_100` / `day75` | `85.0%` / `-0.3923` | **`99.0%` / `-0.0265`** | Post-shim offline eval (`n=100` / `n=75`) |
| Hard Constraints `const30` (Full-Python) | `86.67%` | `90.0%` | Fable/Neon/Astra `100.0%`, GLM-5.4 `96.7%`, DeepSeek `93.3%` (strict AST: Fable `76.7%`, Astra `33.3%`) |
| Aurora 3-Role Composite | `59.1%` | **`97.19%`** | Role-3 composite: `81.67%` -> `96.33%` |

## How to reproduce

```bash
python aurora/scripts/evalAurora3RoleOffline.py --model thinkingmachines/Inkling-2-Mini --adapter austin-starks/Aurora-R1 --suites test_universe_c --preds-dir /tmp/aurora_eval --seed 42
```

Requires `1x H200` GPU (~`8` minutes on standalone `transformers` inside Halo 1.3.0, fitting the 30-minute judge budget; omit `--suites` for all 5 suites). Offline 50k paired bootstraps reproduce in ~`1s` via `python aurora/scripts/computeBootstrapStats.py` on `aurora/results/blind_test_c_per_prompt_9models.json`, and leakage checks run via `python aurora/scripts/auditCompetitionLeakage.py --allow-disclosed-template-overlaps`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
- `whitecircle/halo (1.3.0)`
- `nexustrade` Python SDK (MIT, vendored in `aurora/vendor/nexustrade_sdk`)
- DataLibrary CC-BY-4.0 IEX daily and 1-minute OHLCV datasets (all published evaluation suites)
- Polygon.io daily equities & NexusTrade Tigris daily crypto OHLCV (`<=2023-12-29` training reward scoring only; not redistributed)
- `fja05680/sp500@c31ac3cc` (public S&P 500 constituents)

## Limits

- **Leakage disclosure & monitored suites:** Training ends `<=2023-12-29` on Universe A (`73` tickers) with a 6-month embargo before `2024-07-01` eval on disjoint Universe B (`39`) and C (`48`), with `0` Role-1/Role-2 overlaps. However, `16/60` Blind Test-C constraint prompts reused GRPO training templates verbatim (plus `2` near-dups at Jaccard `0.947`/`0.973`) on unseen Universe-C stocks/dates, and `3/30` `const30` prompts matched `stage2_constraints_120.jsonl`; Clean-44 and Clean-42 confirm `p<0.0001` vs. Base, Astra, Nemotron, GLM-5.4, and Kimi. `Dev-B`, `exec48`, `const30`, `planner_chrono_39`, and `authoring_eval_100` were monitored during development.
- **Returns, drawdown & parity:** None of the 9 models are profitable on average on Blind Test-C (Aurora `-1.35%` return, `-6.50%` alpha vs. `+5.15%` buy-and-hold; `22/60` positive, `9/60` beat B&H). Aurora stays invested `71.5%` of days with higher active MaxDD (`21.23%` vs. `12.61%` to `18.96%`). The internal `avg_cash <= 0.95` gate gated 5 models (Base 8, Nemotron 6, Astra 6, Kimi 5, GLM-5.4 3; rankings unchanged without it). Active-only pairwise leads narrow to `+0.0682` to `+0.1879`. Python-vs-Rust parity (all `210` next-open `5 bps` replays: `1.70pp` median diff, `9.5%` sign disagreement) exceeds the `0.42pp` Aurora-vs-Fable return gap.
- **Decoding, caps & hosting:** Closed flagships ran at `reasoning.effort=low`, Kimi hit `8,192`-token provider caps on `11/60` prompts, `const30` trails flagships (`90.0%` vs. `100.0%`), and the LoRA requires self-hosting.

## Acknowledgment

- Rules read and accepted by: `@austin-starks`, 2026-12-01
