import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="model not trained yet")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan (loads the model once)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["stations"] > 0


def test_search_beaches(client):
    r = client.get("/beaches", params={"q": "santa monica"})
    assert r.status_code == 200
    rows = r.json()
    assert rows and all(row["active"] for row in rows)
    assert all("Santa Monica" in row["beach_name"] for row in rows)


def test_get_station(client):
    assert client.get("/beaches/295").json()["beach_name"] == "Santa Monica State Beach"
    assert client.get("/beaches/999999").status_code == 404


def test_predict_station_past_date(client):
    r = client.get("/predict/295", params={"date": "2024-02-06"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["risk_level"] in {"Low", "Moderate", "High"}
    assert body["context"]["rain_source"] == "era5_archive"


def test_predict_errors(client):
    assert client.get("/predict/999999", params={"date": "2024-02-06"}).status_code == 404
    assert client.get("/predict/295", params={"date": "1990-01-01"}).status_code == 422
    assert client.get("/predict/295", params={"date": "not-a-date"}).status_code == 422


def test_predict_by_beach_name(client):
    r = client.get("/predict", params={"beach": "huntington", "date": "2024-02-06", "limit": 5})
    assert r.status_code == 200
    probs = [p["probability"] for p in r.json()]
    assert len(probs) == 5 and probs == sorted(probs, reverse=True)
    assert client.get("/predict", params={"beach": "zzzz"}).status_code == 404
