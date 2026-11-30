"""Leakage tests for feature construction, on small hand-made data."""
import numpy as np
import pandas as pd

from src import config
from src.features import attach_history, build_history, build_rain_features


def make_sd():
    dates = pd.to_datetime(["2020-01-01", "2020-01-08", "2020-01-09", "2020-01-15"])
    return pd.DataFrame({
        "station_id": 1,
        "sample_date": dates,
        "exceed": [0, 1, 1, 0],
        "n_params": 3,
        "tc": [100.0, 20000.0, 30000.0, 50.0],
        "fc": [10.0, 500.0, 600.0, 5.0],
        "ec": np.nan,
        "ent": [10.0, 200.0, 300.0, 5.0],
        "rain_3d": [0.0, 20.0, 0.0, 0.0],
    })


def test_history_respects_lab_lag():
    sd = make_sd()
    hist = build_history(sd, prior=0.1, prior_wet=0.3)
    f = attach_history(sd, hist)
    # 2020-01-09: the 01-08 result (1 day earlier) is NOT back yet -> last known is 01-01
    assert f.loc[2, "last_exceed"] == 0
    assert f.loc[2, "days_since_last_result"] == 8
    # 2020-01-15: latest known result is 01-09 (exceeded)
    assert f.loc[3, "last_exceed"] == 1
    assert f.loc[3, "days_since_last_result"] == 6
    # the first sample has no history at all
    assert np.isnan(f.loc[0, "last_exceed"])
    # never uses a result less than LAB_LAG_DAYS old
    assert (f["days_since_last_result"].dropna() >= config.LAB_LAG_DAYS).all()


def test_history_rate_excludes_current_day():
    sd = make_sd()
    f = attach_history(sd, build_history(sd, prior=0.0, prior_wet=0.0))
    # on 01-15 known samples are 01-01 (0), 01-08 (1), 01-09 (1): (2 + 0*10) / (3 + 10)
    assert np.isclose(f.loc[3, "hist_exceed_rate"], 2 / 13)


def test_rain_uses_only_previous_days():
    rain = pd.DataFrame({
        "cell_id": "a",
        "date": pd.date_range("2020-01-01", periods=5),
        "precip_mm": [0.0, 10.0, 0.0, 0.0, 50.0],
    })
    r = build_rain_features(rain).set_index("date")
    # 50 mm falls ON 01-05: must not appear in that day's features
    assert r.loc["2020-01-05", "rain_1d"] == 0.0
    assert r.loc["2020-01-05", "rain_3d"] == 10.0
    assert r.loc["2020-01-05", "days_since_rain"] == 3  # last wet day 01-02


def test_new_history_features():
    sd = make_sd()
    f = attach_history(sd, build_history(sd, prior=0.0, prior_wet=0.0))
    # on 01-15, known samples: 01-01 (ent 10), 01-08 (ent 200, wet+exceed), 01-09 (ent 300)
    assert np.isclose(f.loc[3, "ent_max3"], np.log10(300))
    assert np.isclose(f.loc[3, "ent_mean3"], np.mean(np.log10([10, 200, 300])))
    assert f.loc[3, "n_wet_samples"] == 1
    assert np.isclose(f.loc[3, "wet_exceed_rate"], 1 / 11)   # (1 + 0*10) / (1 + 10)
    # on 01-09 the wet 01-08 sample is not yet known
    assert f.loc[2, "n_wet_samples"] == 0
