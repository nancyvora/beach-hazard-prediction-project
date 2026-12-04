import pandas as pd
import pytest
import requests

from src import config


def test_health_and_openapi(client, pipeline):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["stations"] == body["active_stations"] == 6
    assert body["data_through"] == str(pipeline["sample_date"].max().date())
    assert {"low_below", "high_from"} == set(body["risk_bands"])
    assert "/predict" in client.get("/openapi.json").json()["paths"]


def test_beach_search_and_station_lookup(client):
    response = client.get(
        "/beaches", params={"q": "001 fixture", "county": "SAN DIEGO"}
    )
    assert response.status_code == 200
    assert [row["station_id"] for row in response.json()] == [1]
    assert response.json()[0]["active"]
    assert client.get("/beaches/1").json()["beach_name"] == "Fixture Beach 001"
    assert client.get("/beaches/999999").status_code == 404


def test_station_prediction_contract_and_model_score(client, query_date):
    response = client.get("/predict/1", params={"date": str(query_date.date())})
    assert response.status_code == 200
    body = response.json()
    assert body["station"]["station_id"] == 1
    assert body["date"] == str(query_date.date())
    assert len(body["top_factors"]) == 5
    assert body["context"]["rain_source"] == "era5_archive"
    assert pd.Timestamp(
        body["context"]["last_known_result_date"]
    ) <= query_date - pd.Timedelta(days=2)

    predictor = client.app.state.predictor
    features, _ = predictor.features(1, query_date)
    probability = predictor.model.predict_proba(features)[0, 1]
    assert 0 <= body["probability"] <= 1
    assert body["probability"] == round(float(probability), 4)


def test_beach_prediction_is_sorted_repeatable_and_read_only(client):
    files = [
        config.MODEL_PATH,
        config.STATIONS_PARQUET,
        config.STATION_DAY_PARQUET,
        config.RAINFALL_PARQUET,
        config.STATION_CELLS_PARQUET,
    ]
    original = [file.read_bytes() for file in files]
    params = {"beach": "Fixture Beach 001", "date": "2024-03-01"}
    first = client.get("/predict", params=params)
    assert first.status_code == 200
    rows = first.json()
    assert {row["station"]["station_id"] for row in rows} == {1, 2}
    probabilities = [row["probability"] for row in rows]
    assert probabilities == sorted(probabilities, reverse=True)
    for row in rows:
        sid = row["station"]["station_id"]
        assert (
            client.get(f"/predict/{sid}", params={"date": params["date"]}).json() == row
        )
    assert client.get("/predict", params=params).json() == rows
    assert len(client.get("/predict", params={**params, "limit": 1}).json()) == 1
    assert [file.read_bytes() for file in files] == original


@pytest.mark.parametrize(
    ("path", "params", "status"),
    [
        ("/predict/999999", {"date": "2024-03-01"}, 404),
        ("/predict", {"beach": "nonexistent", "date": "2024-03-01"}, 404),
        ("/predict", {"date": "2024-03-01"}, 422),
        ("/predict", {"beach": "Fixture", "limit": 51}, 422),
        ("/predict/1", {"date": "2024-02-30"}, 422),
        ("/predict/1", {"date": "1999-12-31"}, 422),
        ("/predict/1", {"date": "2099-01-01"}, 422),
        ("/beaches", {"limit": 0}, 422),
        ("/stations/1/samples", {"n": 101}, 422),
    ],
)
def test_invalid_requests(client, path, params, status):
    response = client.get(path, params=params)
    assert response.status_code == status
    assert set(response.json()) == {"detail"}
    assert client.get("/health").status_code == 200


def test_details_and_lab_cutoff(client, pipeline):
    last = pipeline.loc[
        pipeline["station_id"].eq(1) & pipeline["sample_date"].lt("2025"), "sample_date"
    ].max()
    next_day = str((last + pd.Timedelta(days=1)).date())
    two_days = str((last + pd.Timedelta(days=2)).date())
    recent = client.get("/stations/1/samples", params={"date": next_day, "n": 1})
    assert recent.status_code == 200
    assert recent.json()["samples"][0]["date"] == str(last.date())
    assert recent.json()["samples"][0]["known"] is False
    known = client.get("/stations/1/samples", params={"date": two_days, "n": 1})
    assert known.json()["samples"][0]["known"] is True

    rain = client.get("/stations/1/rain", params={"date": two_days})
    assert rain.status_code == 200
    assert len(rain.json()["days"]) == 17
    assert rain.json()["source"] == "era5_archive"


def test_predict_maps_escaping_weather_error_to_503(client, monkeypatch):
    def fail(*args):
        raise requests.ConnectionError("simulated outage")

    monkeypatch.setattr(client.app.state.predictor, "predict", fail)
    response = client.get("/predict/1", params={"date": "2024-03-01"})
    assert response.status_code == 503
    assert "Weather service unavailable" in response.json()["detail"]


def test_map_and_frontend(client):
    assert client.get("/").status_code == 200
    response = client.get("/map", params={"date": "2024-03-01"})
    assert response.status_code == 200
    body = response.json()
    assert body["rain_source"] == "era5_archive"
    assert sum(body["counts"].values()) == len(body["stations"]) == 6


def test_beach_shares_one_feature_batch(client, monkeypatch):
    predictor = client.app.state.predictor
    features = predictor._features_batch
    calls = []

    def track(ids, date):
        calls.append(ids)
        return features(ids, date)

    monkeypatch.setattr(predictor, "_features_batch", track)
    response = client.get(
        "/predict", params={"beach": "Fixture Beach 001", "date": "2024-03-01"}
    )
    assert response.status_code == 200
    assert calls == [[1, 2]]
