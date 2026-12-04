"""Leakage tests for feature construction, on small hand-made data."""

import numpy as np
import pandas as pd

from src import config
from src.features import attach_history, build_history, build_rain_features


def make_sd():
    dates = pd.to_datetime(["2020-01-01", "2020-01-08", "2020-01-09", "2020-01-15"])
    return pd.DataFrame(
        {
            "station_id": 1,
            "sample_date": dates,
            "exceed": [0, 1, 1, 0],
            "n_params": 3,
            "tc": [100.0, 20000.0, 30000.0, 50.0],
            "fc": [10.0, 500.0, 600.0, 5.0],
            "ec": np.nan,
            "ent": [10.0, 200.0, 300.0, 5.0],
            "rain_3d": [0.0, 20.0, 0.0, 0.0],
        }
    )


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
    rain = pd.DataFrame(
        {
            "cell_id": "a",
            "date": pd.date_range("2020-01-01", periods=5),
            "precip_mm": [0.0, 10.0, 0.0, 0.0, 50.0],
        }
    )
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
    assert np.isclose(f.loc[3, "wet_exceed_rate"], 1 / 11)  # (1 + 0*10) / (1 + 10)
    # on 01-09 the wet 01-08 sample is not yet known
    assert f.loc[2, "n_wet_samples"] == 0


def test_lab_cutoff_mutations_and_station_isolation():
    first = make_sd().iloc[[0, 0, 0, 0, 0]].copy().reset_index(drop=True)
    first["sample_date"] = pd.to_datetime(
        [
            "2020-01-01",
            "2020-01-03",
            "2020-01-05",
            "2020-01-06",
            "2020-01-07",
        ]
    )
    first["ent"] = [10.0, 100.0, 1000.0, 10000.0, 100000.0]
    first["exceed"] = first["ent"].gt(104).astype(int)
    other = first.assign(station_id=2, ent=999999.0, exceed=1)
    query = first.iloc[[-1]]
    data = pd.concat([first, other], ignore_index=True)
    baseline = attach_history(query, build_history(data, prior=0.0, prior_wet=0.0))
    assert baseline["days_since_last_result"].iloc[0] == 2
    assert baseline["last_ent_log"].iloc[0] == 3.0
    assert baseline["ent_mean3"].iloc[0] == 2.0
    assert baseline["hist_exceed_rate"].iloc[0] == 1 / 13

    ineligible = data["sample_date"].gt("2020-01-05") | data["station_id"].eq(2)
    data.loc[ineligible, "ent"] = 9000.0
    data.loc[ineligible, "exceed"] = 0
    later = first.iloc[[-1]].assign(sample_date=pd.Timestamp("2020-01-08"), exceed=1)
    data = pd.concat([data, later], ignore_index=True)
    mutated = attach_history(query, build_history(data, prior=0.0, prior_wet=0.0))
    pd.testing.assert_frame_equal(baseline, mutated)


def test_split_boundaries_and_priors_use_only_training():
    from src.features import assign_split, history_priors

    dates = pd.Series(
        pd.to_datetime(
            [
                "2021-12-30",
                "2021-12-31",
                "2022-01-01",
                "2023-12-31",
                "2024-01-01",
            ]
        )
    )
    assert assign_split(dates).tolist() == ["train", "train", "valid", "valid", "test"]
    samples = pd.DataFrame(
        {
            "sample_date": dates,
            "exceed": [0, 1, 0, 0, 0],
            "rain_3d": [0, 12, 12, 12, 12],
        }
    )
    assert history_priors(samples) == (0.5, 1.0)
    samples.loc[2:, "exceed"] = 1
    assert history_priors(samples) == (0.5, 1.0)


def test_rain_isolated_by_cell_and_missing_day_stays_missing():
    rain = pd.DataFrame(
        {
            "cell_id": ["a"] * 4 + ["b"] * 4,
            "date": list(pd.date_range("2024-02-26", periods=4)) * 2,
            "precip_mm": [1.0, np.nan, 2.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
    result = build_rain_features(rain).set_index(["cell_id", "date"])
    date = pd.Timestamp("2024-02-29")
    assert result.loc[("a", date), "rain_1d"] == 2.0
    assert pd.isna(result.loc[("a", date), "rain_3d"])
    assert result.loc[("b", date), "rain_3d"] == 300.0
