"""Load the Epoch AI snapshot and reproduce the processed dataset.

Usage:
    python -m si_forecast_lab.load            # rebuild data/processed/ from data/raw/
    python -m si_forecast_lab.load --download # fetch a fresh snapshot into data/raw/ first

The raw file is never modified. Processing keeps one row per notable model that
has both a publication date and a training compute estimate, and adds a
fractional publication year and log10 of training compute.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_FILE = RAW_DIR / "notable_ai_models.csv"
PROCESSED_FILE = PROCESSED_DIR / "notable_models_compute.csv"
SUMMARY_FILE = PROCESSED_DIR / "dataset_summary.json"

SOURCE_URL = "https://epoch.ai/data/notable_ai_models.csv"
DAYS_PER_YEAR = 365.25

RAW_COLUMNS = {
    "Model": "model",
    "Organization": "organization",
    "Publication date": "publication_date",
    "Domain": "domain",
    "Training compute (FLOP)": "training_compute_flop",
    "Parameters": "parameters",
    "Confidence": "confidence",
    "Frontier model": "frontier_model",
}

PROCESSED_COLUMNS = [
    "model",
    "organization",
    "publication_date",
    "year",
    "domain",
    "training_compute_flop",
    "log10_compute",
    "parameters",
    "confidence",
    "frontier_model",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_snapshot(dest: Path = RAW_FILE, url: str = SOURCE_URL) -> Path:
    """Download the current Epoch AI notable models CSV to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp:
        dest.write_bytes(resp.read())
    return dest


def fractional_year(dates: pd.Series) -> pd.Series:
    """Year plus the fraction of the year elapsed, using a 365.25-day year."""
    dates = pd.to_datetime(dates, errors="coerce")
    return dates.dt.year + (dates.dt.day_of_year - 1) / DAYS_PER_YEAR


def read_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")
    return df


def process(raw: pd.DataFrame) -> pd.DataFrame:
    """Select and clean the columns used for fitting."""
    df = raw[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS).copy()
    df["publication_date"] = pd.to_datetime(df["publication_date"], errors="coerce")
    df["training_compute_flop"] = pd.to_numeric(df["training_compute_flop"], errors="coerce")
    df["parameters"] = pd.to_numeric(df["parameters"], errors="coerce")
    keep = df["publication_date"].notna() & (df["training_compute_flop"] > 0)
    df = df[keep].copy()
    df["year"] = fractional_year(df["publication_date"])
    df["log10_compute"] = np.log10(df["training_compute_flop"])
    df["frontier_model"] = df["frontier_model"].astype("boolean").fillna(False).astype(bool)
    df["confidence"] = df["confidence"].fillna("Unknown")
    df["publication_date"] = df["publication_date"].dt.strftime("%Y-%m-%d")
    df = df.sort_values(["publication_date", "model"], kind="mergesort").reset_index(drop=True)
    return df[PROCESSED_COLUMNS]


def summarize(raw: pd.DataFrame, processed: pd.DataFrame, raw_path: Path = RAW_FILE) -> dict:
    dates = pd.to_datetime(raw["Publication date"], errors="coerce")
    recent = raw[dates >= "2023-01-01"]
    return {
        "raw_file": "data/raw/" + raw_path.name,
        "raw_sha256": sha256(raw_path),
        "notable_models_in_raw": int(len(raw)),
        "models_with_training_compute": int(len(processed)),
        "share_with_training_compute": round(len(processed) / len(raw), 4),
        "notable_models_since_2023": int(len(recent)),
        "models_since_2023_with_training_compute": int(recent["Training compute (FLOP)"].notna().sum()),
        "first_publication_date": processed["publication_date"].min(),
        "last_publication_date": processed["publication_date"].max(),
        "frontier_models_with_training_compute": int(processed["frontier_model"].sum()),
        "confidence_counts": {k: int(v) for k, v in processed["confidence"].value_counts().items()},
    }


def build(raw_path: Path = RAW_FILE, out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, dict]:
    raw = read_raw(raw_path)
    processed = process(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed.to_csv(out_dir / PROCESSED_FILE.name, index=False, float_format="%.6g")
    summary = summarize(raw, processed, raw_path)
    (out_dir / SUMMARY_FILE.name).write_text(json.dumps(summary, indent=2) + "\n")
    return processed, summary


def load_processed(path: Path = PROCESSED_FILE) -> pd.DataFrame:
    """Read the processed dataset, rebuilding it from the raw snapshot if needed."""
    if not path.exists():
        build()
    df = pd.read_csv(path)
    df["frontier_model"] = df["frontier_model"].astype(bool)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="download a fresh snapshot before processing")
    args = parser.parse_args(argv)
    if args.download:
        download_snapshot()
        print(f"downloaded {SOURCE_URL} -> data/raw/{RAW_FILE.name}")
    processed, summary = build()
    print(f"wrote data/processed/{PROCESSED_FILE.name} ({len(processed)} rows)")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
