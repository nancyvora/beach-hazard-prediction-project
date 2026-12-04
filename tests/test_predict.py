"""Verify training-serving parity and weather fallback without a live service."""

import numpy as np
import pandas as pd
import pytest
import requests

import src.predict as serving
from src.features import CATEGORICAL_COLS, FEATURE_COLS


def test_serving_features_match_training(pipeline, predictor):
    first_samples = pipeline.groupby("station_id").head(1)
    rows = pd.concat([first_samples, pipeline.sample(24, random_state=42)])
    for _, row in rows.iterrows():
        input_frame, meta = predictor.features(
            int(row["station_id"]), row["sample_date"]
        )
        assert list(input_frame) == FEATURE_COLS
        assert meta["rain_source"] == "era5_archive"
        for name in FEATURE_COLS:
            expected = row[name]
            actual = input_frame.iloc[0][name]
            if pd.isna(expected):
                assert pd.isna(actual), name
            elif name in CATEGORICAL_COLS:
                assert actual == expected, name
            else:
                assert np.isclose(actual, expected, rtol=0, atol=1e-9), name


def test_prediction_without_current_measurement(predictor, query_date):
    selected = predictor.station_days.query(
        "station_id == 1 and sample_date == @query_date"
    )
    assert selected.empty

    out = predictor.predict(1, query_date)
    assert 0 <= out["probability"] <= 1
    assert out["risk_level"] in {"Low", "Moderate", "High"}
    assert len(out["top_factors"]) == 5
    assert out["exceed_predicted"] == (out["risk_level"] == "High")


def test_batch_matches_single(predictor, query_date):
    batch = predictor.predict_all(query_date)
    assert len(batch["stations"]) == 6
    assert sum(batch["counts"].values()) == len(batch["stations"])
    for row in batch["stations"]:
        single = predictor.predict(row["station_id"], query_date)
        assert single["probability"] == row["probability"]
        assert single["risk_level"] == row["risk_level"]


@pytest.mark.parametrize("date", ["2000-01-01", "2024-03-01"])
def test_beach_batch_matches_entire_single_payload_across_rain_cells(predictor, date):
    station_ids = [6, 3, 1, 2]
    assert predictor.predict_many(station_ids, date) == [
        predictor.predict(sid, date) for sid in station_ids
    ]


def test_unknown_station(predictor, query_date):
    with pytest.raises(serving.StationNotFound):
        predictor.predict(999999, query_date)


def test_no_history_and_risk_band_boundaries(predictor):
    result = predictor.predict(1, "2000-01-01")
    assert 0 <= result["probability"] <= 1
    assert result["context"]["last_known_result_date"] is None
    assert any("No earlier lab results" in warning for warning in result["warnings"])
    assert predictor.risk_level(predictor.bands["high_from"]) == "High"
    assert predictor.risk_level(predictor.bands["low_below"]) == "Moderate"
    assert (
        predictor.risk_level(np.nextafter(predictor.bands["low_below"], -np.inf))
        == "Low"
    )


@pytest.mark.parametrize("archive_works", [True, False])
def test_weather_outage_uses_fallback_and_short_cache(
    predictor, monkeypatch, archive_works
):
    def outage(*args, **kwargs):
        raise requests.ConnectionError("simulated outage")

    today = pd.Timestamp("2026-03-08")
    monkeypatch.setattr(serving, "fetch_forecast_many", outage)

    def archive(points, start, end):
        assert start == "2026-03-06"
        assert not points.empty
        day = today - pd.Timedelta(days=1)
        return points.assign(date=day, precip_mm=1.0)[["cell_id", "date", "precip_mm"]]

    monkeypatch.setattr(
        serving, "fetch_archive_many", archive if archive_works else outage
    )
    result = predictor.predict_all(today)
    detail = predictor.predict(1, today)
    source = "archive_recent" if archive_works else "unavailable"
    assert source in result["rain_source"]
    assert result["warning"] in detail["warnings"]
    assert detail["context"]["rain_yesterday_mm"] == (1.0 if archive_works else None)
    assert predictor._batch_cache[(today, True)][2] == serving.RETRY_FAILED_SECONDS
