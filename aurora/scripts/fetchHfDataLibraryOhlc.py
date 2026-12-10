#!/usr/bin/env python3
"""
Fetch legally redistributable Daily & 1-Minute OHLCV bundles from HF Data Library
(https://hfdatalibrary.com, DOI: 10.5281/zenodo.19501604).

Unbiased Held-Out Design:
- Universe A (24 train tickers): 10 broad/sector ETFs + 14 large-cap stocks.
- Universe B (24 strictly unseen eval tickers): 12 macro/sector ETFs + 12 stocks
  drawn deterministically with random.Random(42) from the top-350 liquid non-ETF
  non-Universe-A tickers on api.hfdatalibrary.com/v1/symbols (zero cherry-picking).
- Minute Universe (12 broad ETFs): 6 Train (SPY, QQQ, TLT, GLD, XLK, XLF) +
  6 strictly unseen Eval (IWM, XLU, XLY, HYG, DIA, SLV), sliced to 6 multi-regime
  1-month windows (with 5-day indicator warmup) to stay compact (~10 MB) and fast.

License & Attribution (MUST be preserved when redistributing):
- Compilation: Creative Commons Attribution 4.0 International (CC-BY-4.0),
  Ahmed Elkassabgi, University of Central Arkansas (DOI: 10.5281/zenodo.19501604).
- Upstream source: "Data provided for free by IEX. By accessing or using IEX
  Historical Data, you agree to the IEX Historical Data Terms of Use
  (https://www.iex.io/legal/hist-data-terms)."
- Terms: https://hfdatalibrary.com/pages/terms (academic & ML research use only).

DRY RUN by default. Pass --execute with HFDATALIBRARY_API_KEY in env to download.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Tuple

import pandas as pd


# ZERO bond ETFs (price-only IEX bars omit bond interest distributions; equity price-only gap is disclosed & affects B&H equally)
UNIVERSE_A = [
    "SPY", "QQQ", "GLD", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP",
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "JPM", "XOM", "WMT", "JNJ",
    "AVGO", "HD", "PG", "COST", "CRM",
]
UNIVERSE_B_ETFS = [
    "IWM", "DIA", "SLV", "USO", "GDX", "XLY", "XLU", "XLB", "XLC", "XBI", "KRE", "XRT",
]
# Deterministically sampled with random.Random(42) from top-350 liquid non-ETF pool (314 candidates)
UNIVERSE_B_STOCKS_SEED42 = [
    "AFRM", "ALGN", "BMY", "CB", "CF", "COIN", "EXPE", "GD", "HLT", "NUE", "TMUS", "VLO",
]
UNIVERSE_B = UNIVERSE_B_ETFS + UNIVERSE_B_STOCKS_SEED42
ALL_DAILY_TICKERS = UNIVERSE_A + UNIVERSE_B

# Ultra-dense Q5 non-bond ETFs ONLY (all rank #13-#319, 6.6-9.0 MB 1-min clean bars; no DIA/SLV/HYG/TLT gaps)
MINUTE_TRAIN_TICKERS = ["SPY", "QQQ", "SMH", "XLE", "XLK", "XLF"]
MINUTE_EVAL_TICKERS = ["IWM", "GDX", "KRE", "XLU", "XBI", "XLY"]
ALL_MINUTE_TICKERS = MINUTE_TRAIN_TICKERS + MINUTE_EVAL_TICKERS

# (label, warmup_start, eval_start, eval_end)
MINUTE_WINDOWS: List[Tuple[str, str, str, str]] = [
    ("M_T1_2022_09", "2022-08-22", "2022-09-01", "2022-09-30"),
    ("M_T2_2023_11", "2023-10-23", "2023-11-01", "2023-11-30"),
    ("M_T3_2024_04", "2024-03-21", "2024-04-01", "2024-04-30"),
    ("M_E1_2024_08", "2024-07-22", "2024-08-01", "2024-08-30"),
    ("M_E2_2025_04", "2025-03-21", "2025-04-01", "2025-04-30"),
    ("M_E3_2026_10", "2026-09-21", "2026-10-01", "2026-10-30"),
]

BASE_URL = "https://api.hfdatalibrary.com/v1"
OHLC_DIR = Path(os.environ.get("AURORA_DATA_DIR", str(Path(__file__).resolve().parents[3] / "halo-competition" / "data"))) / "ohlc"
DEFAULT_DAILY_OUT = OHLC_DIR / "iex_daily_ohlcv_48_unbiased.parquet"
DEFAULT_MINUTE_OUT = OHLC_DIR / "iex_1min_ohlcv_12_windows.parquet"


def fetch_ticker(ticker: str, api_key: str, timeframe: str = "daily", max_retries: int = 3) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            if timeframe == "1min":
                url = f"{BASE_URL}/bars/{urllib.parse.quote(ticker)}?version=clean"
                req = urllib.request.Request(
                    url,
                    headers={"X-API-Key": api_key, "User-Agent": "curl/8.7.1"},
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw_bytes = resp.read()
            else:
                token_url = (
                    f"{BASE_URL}/download-token/{urllib.parse.quote(ticker)}"
                    f"?version=clean&timeframe={urllib.parse.quote(timeframe)}&format=parquet"
                )
                req = urllib.request.Request(
                    token_url,
                    headers={"X-API-Key": api_key, "User-Agent": "curl/8.7.1"},
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                dl_url = payload["url"]
                dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "curl/8.7.1"})
                with urllib.request.urlopen(dl_req, timeout=30) as resp:
                    raw_bytes = resp.read()

            df = pd.read_parquet(io.BytesIO(raw_bytes))
            df.columns = [c.lower() for c in df.columns]
            if "datetime" in df.columns and "date" not in df.columns:
                df = df.rename(columns={"datetime": "date"})
            df["ticker"] = ticker
            keep = [c for c in ["date", "ticker", "open", "high", "low", "close", "volume"] if c in df.columns]
            return df[keep]
        except Exception as exc:
            last_err = exc
            print(f"    [retry {attempt}/{max_retries}] {ticker} ({timeframe}) failed: {exc}", flush=True)
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed fetching {ticker} ({timeframe}) after {max_retries} attempts: {last_err}")


def _write_bundle(
    combined: pd.DataFrame,
    out_path: Path,
    timeframe: str,
    extra_meta: dict,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_path, index=False, compression="zstd")
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta = {
        "file": out_path.name,
        "timeframe": timeframe,
        "sha256": sha256,
        "rows": len(combined),
        "tickers": sorted(combined["ticker"].unique().tolist()),
        "min_date": str(combined["date"].min()),
        "max_date": str(combined["date"].max()),
        "source": "HF Data Library (https://hfdatalibrary.com, DOI: 10.5281/zenodo.19501604)",
        "license": "CC-BY-4.0 (research & educational use; see https://hfdatalibrary.com/pages/terms)",
        "terms_url": "https://hfdatalibrary.com/pages/terms",
        "upstream_attribution": (
            "Data provided for free by IEX. By accessing or using IEX Historical Data, "
            "you agree to the IEX Historical Data Terms of Use (https://www.iex.io/legal/hist-data-terms)."
        ),
        "research_notice": "For academic and ML benchmark research only. Not for live trading or investment advice.",
        **extra_meta,
    }
    meta_path = out_path.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {len(combined):,} rows ({out_path.stat().st_size / 1e6:.2f} MB) -> {out_path}")
    print(f"SHA-256: {sha256} | Range: {meta['min_date']} -> {meta['max_date']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download frozen CC-BY-4.0 / IEX HIST Daily & 1-Minute bundles")
    parser.add_argument("--mode", choices=["daily", "1min", "both"], default="both")
    parser.add_argument("--daily-out", type=Path, default=DEFAULT_DAILY_OUT)
    parser.add_argument("--minute-out", type=Path, default=DEFAULT_MINUTE_OUT)
    parser.add_argument("--execute", action="store_true", help="Actually download files (default: dry run)")
    args = parser.parse_args()

    print(f"Mode: {args.mode}")
    print(f"Daily tickers: {len(ALL_DAILY_TICKERS)} (Unbiased seed=42 Universe B stocks: {UNIVERSE_B_STOCKS_SEED42})")
    print(f"1-Min tickers: {len(ALL_MINUTE_TICKERS)} (Train: {MINUTE_TRAIN_TICKERS} | Eval: {MINUTE_EVAL_TICKERS})")
    print("License: CC-BY-4.0 (HF Data Library, DOI 10.5281/zenodo.19501604) + IEX HIST Terms of Use")

    if not args.execute:
        print("\n[DRY RUN] Pass --execute with HFDATALIBRARY_API_KEY in env to download.")
        return 0

    api_key = os.environ.get("HFDATALIBRARY_API_KEY", "").strip()
    if not api_key:
        print("ERROR: HFDATALIBRARY_API_KEY environment variable is required with --execute", file=sys.stderr)
        return 1

    if args.mode in ("daily", "both"):
        cache_dir = OHLC_DIR / ".cache_daily"
        cache_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for idx, sym in enumerate(ALL_DAILY_TICKERS, 1):
            cache_file = cache_dir / f"{sym}.parquet"
            if cache_file.exists() and cache_file.stat().st_size > 100:
                df = pd.read_parquet(cache_file)
                print(f"  [daily {idx:02d}/{len(ALL_DAILY_TICKERS)}] Cached {sym} ({len(df)} rows)", flush=True)
            else:
                print(f"  [daily {idx:02d}/{len(ALL_DAILY_TICKERS)}] Fetching {sym}...", flush=True)
                df = fetch_ticker(sym, api_key, timeframe="daily")
                df.to_parquet(cache_file, index=False)
                time.sleep(0.65)
            frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        combined["date"] = pd.to_datetime(combined["date"]).dt.tz_localize(None).dt.normalize()
        combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)
        _write_bundle(
            combined,
            args.daily_out,
            "daily",
            {
                "universe_a": UNIVERSE_A,
                "universe_b": UNIVERSE_B,
                "universe_b_etfs": UNIVERSE_B_ETFS,
                "universe_b_stocks_seed42": UNIVERSE_B_STOCKS_SEED42,
                "universe_b_sampling_note": "12 stocks randomly sampled with random.Random(42) from top-350 liquid non-ETF non-Universe-A tickers on api.hfdatalibrary.com/v1/symbols (314 candidates).",
            },
        )

    if args.mode in ("1min", "both"):
        cache_dir = OHLC_DIR / ".cache_1min"
        cache_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for idx, sym in enumerate(ALL_MINUTE_TICKERS, 1):
            cache_file = cache_dir / f"{sym}.parquet"
            if cache_file.exists() and cache_file.stat().st_size > 1000:
                df = pd.read_parquet(cache_file)
                print(f"  [1min {idx:02d}/{len(ALL_MINUTE_TICKERS)}] Cached {sym} ({len(df):,} rows)", flush=True)
            else:
                print(f"  [1min {idx:02d}/{len(ALL_MINUTE_TICKERS)}] Fetching {sym} (full clean 1min parquet)...", flush=True)
                df = fetch_ticker(sym, api_key, timeframe="1min")
                df.to_parquet(cache_file, index=False)
                time.sleep(0.75)
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            # Slice to the 6 multi-regime 1-month windows (incl. 5-day warmup)
            mask = pd.Series(False, index=df.index)
            for _label, w_warm, _w_start, w_end in MINUTE_WINDOWS:
                t0 = pd.Timestamp(w_warm)
                t1 = pd.Timestamp(w_end) + pd.Timedelta(days=1)
                mask |= (df["date"] >= t0) & (df["date"] < t1)
            sliced = df[mask].copy()
            print(f"    -> sliced {sym} to {len(sliced):,} minute bars across {len(MINUTE_WINDOWS)} windows", flush=True)
            frames.append(sliced)
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)
        _write_bundle(
            combined,
            args.minute_out,
            "1min",
            {
                "minute_train_tickers": MINUTE_TRAIN_TICKERS,
                "minute_eval_tickers": MINUTE_EVAL_TICKERS,
                "minute_windows": [
                    {"label": l, "warmup_start": ws, "eval_start": es, "eval_end": ee}
                    for l, ws, es, ee in MINUTE_WINDOWS
                ],
            },
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
