from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from scripts.pipeline_fixture import fixture_paths, write_inputs
from src import config
from src.features import CATEGORICAL_COLS, FEATURE_COLS, TARGET
from src.ingest import build_results_table, clean_chunk
from src.labels import add_labels, pivot_station_day


def test_cleaning_types_bounds_and_drop_counts():
    raw = pd.DataFrame(
        {
            "SampleDate": ["2024-02-29"] * 7
            + ["2024-02-30", "1999-12-31", "2099-01-01"],
            "Qualifier": ["<", " > ", "=", "=", "=", "", "="] + ["="] * 3,
            "Result": ["10", "24196", "35", "-3", "40", "20", None] + ["40"] * 3,
            "Unit": ["MPN/100ml"] * 4 + ["Copies/100ml"] + ["CFU/100ml"] * 5,
            "SampleType": "Results",
        }
    )
    raw.loc[len(raw)] = ["2024-02-29", "=", "42", "MPN/100ml", "Duplicate"]
    before = raw.copy(deep=True)
    counts = {}
    clean = clean_chunk(raw, counts)

    pd.testing.assert_frame_equal(raw, before)
    assert clean["result"].tolist() == [10, 24196, 35]
    assert clean["censor"].tolist() == ["below", "above", "exact"]
    assert pd.api.types.is_numeric_dtype(clean["result"])
    assert pd.api.types.is_datetime64_any_dtype(clean["sample_date"])
    assert clean["result"].notna().all() and clean["result"].ge(0).all()
    assert clean["sample_date"].between(config.MIN_DATE, pd.Timestamp.today()).all()
    assert counts == {
        "raw": 11,
        "bad_or_old_date": 3,
        "not_routine_result": 1,
        "unsupported_unit": 1,
        "unusable_qualifier": 1,
        "missing_or_negative_result": 2,
    }
    assert counts["raw"] - sum(n for name, n in counts.items() if name != "raw") == len(
        clean
    )


def test_cleaning_counts_non_numeric_results_with_string_dtype():
    """build_results_table reads Result as pandas "string"; a non-numeric value then
    becomes <NA>, and it must still be counted as dropped so the report reconciles."""
    raw = pd.DataFrame(
        {
            "SampleDate": ["2024-02-29"] * 4,
            "Qualifier": pd.array(["="] * 4, dtype="string"),
            "Result": pd.array(["35", "abc", "-3", None], dtype="string"),
            "Unit": "MPN/100ml",
            "SampleType": "Results",
        }
    )
    counts = {}
    clean = clean_chunk(raw, counts)

    assert clean["result"].tolist() == [35]
    assert counts["missing_or_negative_result"] == 3
    assert counts["raw"] - sum(n for name, n in counts.items() if name != "raw") == len(
        clean
    )


def test_cleaning_repeatability_and_exact_duplicates(tmp_path, capsys):
    with fixture_paths(tmp_path):
        write_inputs(240, station_count=3, cell_count=2, beach_size=1)
        raw = config.RAW_CSV
        duplicate = (
            pd.read_csv(raw)
            .query("Unit == 'MPN/100ml' and SampleType == 'Results'")
            .iloc[[0]]
        )
        duplicate.to_csv(raw, mode="a", index=False, header=False)
        input_hash = sha256(raw.read_bytes()).hexdigest()
        first = build_results_table()
        output_hash = sha256(config.RESULTS_PARQUET.read_bytes()).hexdigest()
        rows = [line.split() for line in capsys.readouterr().out.splitlines()]
        assert ["exact_duplicate", "1"] in rows
        second = build_results_table()
        pd.testing.assert_frame_equal(first, second)
        assert sha256(config.RESULTS_PARQUET.read_bytes()).hexdigest() == output_hash
        assert sha256(raw.read_bytes()).hexdigest() == input_hash
        assert not first.duplicated().any()


@pytest.mark.parametrize(
    ("censor", "value", "expected"),
    [
        ("exact", 104, 0),
        ("exact", 105, 1),
        ("below", 10, 0),
        ("below", 500, 0),
        ("above", 24_196, 1),
        ("above", 50, 0),
        ("above", 104, 0),
    ],
)
def test_final_label_censor_and_threshold_contract(censor, value, expected):
    rows = {"ent": [value], "ent_censor": [censor]}
    for name in ("fc", "tc", "ec"):
        rows[name] = [np.nan]
        rows[f"{name}_censor"] = [None]
    out = add_labels(pd.DataFrame(rows))
    assert len(out) == 1
    assert out["ent_exceed"].iat[0] == out[TARGET].iat[0] == expected


def test_worst_measurement_and_coliform_ratio():
    raw = pd.DataFrame(
        {
            "station_id": [1] * 5,
            "sample_date": pd.to_datetime(["2024-01-01"] * 4 + ["2024-01-02"]),
            "param": ["ent", "ent", "tc", "fc", "tc"],
            "result": [10.0, 80.0, 2000.0, 250.0, 0.0],
            "censor": "exact",
        }
    )
    out = add_labels(pivot_station_day(raw))
    assert out.index.is_unique
    assert out["ent"].iloc[0] == 80
    assert out["tc_ratio_exceed"].tolist() == [1, 0]
    assert out[TARGET].tolist() == [1, 0]
    assert out["n_params"].tolist() == [3, 1]


def test_feature_output_schema_and_join_cardinality(pipeline):
    station_days = pd.read_parquet(config.STATION_DAY_PARQUET)
    cells = pd.read_parquet(config.STATION_CELLS_PARQUET)
    stations = pd.read_parquet(config.STATIONS_PARQUET)
    keys = ["station_id", "sample_date"]
    assert stations["station_id"].is_unique
    assert cells["station_id"].is_unique
    assert (
        not pipeline[["station_id", "cell_id", "sample_date", TARGET]]
        .isna()
        .any()
        .any()
    )
    assert pd.MultiIndex.from_frame(pipeline[keys]).is_unique
    pd.testing.assert_frame_equal(pipeline[keys], station_days[keys])
    assert pipeline[TARGET].isin([0, 1]).all()
    assert list(pipeline.columns[6:]) == FEATURE_COLS
    assert all(
        isinstance(pipeline[c].dtype, pd.CategoricalDtype) for c in CATEGORICAL_COLS
    )
    assert set(FEATURE_COLS).isdisjoint(
        {TARGET, "ent", "fc", "tc", "ec", "station_id", "beach_id"}
    )
    assert pipeline["hist_exceed_rate"].dropna().between(0, 1).all()
