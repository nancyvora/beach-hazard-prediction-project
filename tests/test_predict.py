"""The serving path must build exactly the same features as the training pipeline."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import FEATURE_COLS

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="model not trained yet")


@pytest.fixture(scope="module")
def predictor():
    from src.predict import Predictor
    return Predictor()


def test_serving_features_match_training(predictor):
    f = pd.read_parquet(config.FEATURES_PARQUET)
    sample = f.sample(150, random_state=0)
    for _, row in sample.iterrows():
        X, _ = predictor.features(int(row["station_id"]), row["sample_date"])
        for c in FEATURE_COLS:
            a, b = X.iloc[0][c], row[c]
            if isinstance(b, (float, np.floating)) and np.isnan(b):
                assert pd.isna(a), (c, row["station_id"], row["sample_date"])
            elif isinstance(b, (int, float, np.number)):
                assert np.isclose(float(a), float(b)), (c, a, b)
            else:
                assert str(a) == str(b), (c, a, b)


def test_predict_output(predictor):
    out = predictor.predict(243, "2025-01-10")
    assert 0 <= out["probability"] <= 1
    assert out["risk_level"] in {"Low", "Moderate", "High"}
    assert len(out["top_factors"]) == 5


def test_batch_matches_single(predictor):
    batch = predictor.predict_all("2024-02-06")
    for row in batch["stations"][:50:10]:
        single = predictor.predict(row["station_id"], "2024-02-06")
        assert abs(single["probability"] - row["probability"]) < 1e-4


def test_unknown_station(predictor):
    from src.predict import StationNotFound
    with pytest.raises(StationNotFound):
        predictor.predict(999999, "2025-01-10")


def test_search(predictor):
    res = predictor.search("doheny")
    assert res and all("Doheny" in r["beach_name"] for r in res)


def test_rain_fallbacks(predictor, monkeypatch):
    """Map and predictions keep working when live weather services fail."""
    import requests
    import src.predict as sp

    def boom(*a, **k):
        raise requests.ConnectionError("simulated outage")

    today = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

    # forecast server down, archive server up -> recent observed rain, warning
    monkeypatch.setattr(sp, "fetch_forecast_many", boom)
    fake = predictor.cells.assign(date=pd.Timestamp(today), precip_mm=1.0)[["cell_id", "date", "precip_mm"]]
    monkeypatch.setattr(sp, "fetch_archive_many", lambda *a, **k: fake)
    predictor._forecast = None
    predictor._batch_cache.clear()
    m = predictor.predict_all(today)
    assert "archive_recent" in m["rain_source"] and m["warning"]

    # both down -> still answers, rain for missing days stays NaN, warning says so
    monkeypatch.setattr(sp, "fetch_archive_many", boom)
    predictor._forecast = None
    predictor._batch_cache.clear()
    m = predictor.predict_all(today)
    assert "unavailable" in m["rain_source"] and "unavailable" in m["warning"]
    out = predictor.predict(m["stations"][0]["station_id"], today)
    assert any("unavailable" in w for w in out["warnings"])
    assert out["context"]["rain_yesterday_mm"] is None   # missing, not silently 0
    # the degraded map is cached only briefly
    assert predictor._batch_cache[(pd.Timestamp(today), True)][2] == sp.RETRY_FAILED_SECONDS
    predictor._forecast = None
    predictor._batch_cache.clear()
