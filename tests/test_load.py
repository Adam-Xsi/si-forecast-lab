import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from si_forecast_lab import load

ROOT = Path(__file__).resolve().parents[1]


def test_snapshot_is_present_and_has_expected_columns():
    raw = load.read_raw()
    for col in load.RAW_COLUMNS:
        assert col in raw.columns
    assert len(raw) > 1000


def test_process_keeps_only_models_with_date_and_compute():
    raw = pd.DataFrame(
        {
            "Model": ["a", "b", "c", "d"],
            "Organization": ["x"] * 4,
            "Publication date": ["2020-01-01", "2021-06-15", None, "2019-03-01"],
            "Domain": ["Language"] * 4,
            "Training compute (FLOP)": [1e20, np.nan, 1e18, 0.0],
            "Parameters": [1e9, 2e9, 3e9, 4e9],
            "Confidence": ["Confident", None, "Likely", "Likely"],
            "Frontier model": [True, np.nan, np.nan, True],
        }
    )
    out = load.process(raw)
    assert list(out["model"]) == ["a"]
    assert list(out.columns) == load.PROCESSED_COLUMNS
    assert bool(out.loc[0, "frontier_model"]) is True


def test_missing_confidence_and_frontier_are_filled():
    raw = pd.DataFrame(
        {
            "Model": ["a"],
            "Organization": ["x"],
            "Publication date": ["2020-01-01"],
            "Domain": ["Language"],
            "Training compute (FLOP)": [1e20],
            "Parameters": [np.nan],
            "Confidence": [None],
            "Frontier model": [np.nan],
        }
    )
    out = load.process(raw)
    assert out.loc[0, "confidence"] == "Unknown"
    assert bool(out.loc[0, "frontier_model"]) is False


def test_fractional_year():
    years = load.fractional_year(pd.Series(["2000-01-01", "2001-01-01", "2020-07-02"]))
    assert years.iloc[0] == pytest.approx(2000.0)
    assert years.iloc[1] == pytest.approx(2001.0)
    assert 2020.49 < years.iloc[2] < 2020.51


def test_missing_columns_raise(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"Model": ["a"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load.read_raw(bad)


def test_build_reproduces_processed_files(tmp_path):
    processed, summary = load.build(out_dir=tmp_path)
    written = pd.read_csv(tmp_path / "notable_models_compute.csv")
    assert len(written) == len(processed) == summary["models_with_training_compute"]
    assert summary["models_with_training_compute"] <= summary["notable_models_in_raw"]
    assert (written["training_compute_flop"] > 0).all()
    np.testing.assert_allclose(written["log10_compute"], np.log10(written["training_compute_flop"]), atol=1e-4)
    saved = json.loads((tmp_path / "dataset_summary.json").read_text())
    assert saved["raw_sha256"] == load.sha256(load.RAW_FILE)


def test_committed_processed_file_matches_rebuild(tmp_path):
    committed = ROOT / "data" / "processed" / "notable_models_compute.csv"
    if not committed.exists():
        pytest.skip("processed file not built yet")
    load.build(out_dir=tmp_path)
    assert (tmp_path / "notable_models_compute.csv").read_text() == committed.read_text()
