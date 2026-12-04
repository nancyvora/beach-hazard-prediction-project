"""Score stations on any date with the trained model.

Builds the same features as src/features.py, for one or many stations on a date:
  * station history  -> latest lab results known by that date (2-day lab lag)
  * rain             -> local ERA5 archive; for recent days (archive lags ~1 week)
                        the Open-Meteo forecast API, falling back to the archive API
  * calendar, static -> computed directly

Usage
  python -m src.predict 295                 # station 295, today
  python -m src.predict 295 2024-02-06      # a past date
"""
import logging
import sys
import time
from functools import cached_property

import joblib
import numpy as np
import pandas as pd
import requests

from src import config
from src.features import (CATEGORICAL_COLS, FEATURE_COLS, attach_history, build_history,
                          build_rain_features, calendar_features, history_priors,
                          sample_rain, station_static)
from src.weather import fetch_archive_many, fetch_forecast_many

log = logging.getLogger("uvicorn.error")

FORECAST_TTL_SECONDS = 3600
RETRY_FAILED_SECONDS = 300   # after a forecast-server failure, retry it after 5 minutes
BATCH_CACHE_SECONDS = 3600
MAX_DAYS_AHEAD = 2           # rain features use D-1, forecast covers ~3 days
STALE_HISTORY_DAYS = 30      # warn when the latest known lab result is older than this
ACTIVE_WITHIN_DAYS = 365     # a station is "active" if sampled within this of the dataset end

# Plain-English names for explanation output
FEATURE_LABELS = {
    "roll5_exceed_rate": "Exceedances in last 5 known samples",
    "hist_exceed_rate": "Station's long-run exceedance rate",
    "exceed_365d": "Exceedances in the past year",
    "last_exceed": "Last known sample exceeded",
    "days_since_last_exceed": "Days since last exceedance",
    "last_ent_log": "Last Enterococcus level (log10)",
    "last_tc_log": "Last total coliform level (log10)",
    "last_fc_log": "Last fecal coliform level (log10)",
    "last_ec_log": "Last E. coli level (log10)",
    "last_n_params": "Tests in last sample",
    "ent_mean3": "Avg Enterococcus, last 3 samples (log10)",
    "ent_max3": "Max Enterococcus, last 3 samples (log10)",
    "wet_exceed_rate": "Station's failure rate after rain",
    "n_wet_samples": "Past samples taken after rain",
    "days_since_last_result": "Days since last known result",
    "hist_n_samples": "Number of past samples",
    "days_since_prev_visit": "Days since previous visit",
    "rain_1d": "Rain yesterday",
    "rain_3d": "Rain in previous 3 days",
    "rain_7d": "Rain in previous 7 days",
    "rain_30d": "Rain in previous 30 days",
    "rain_max_3d": "Wettest day in previous 3",
    "days_since_rain": "Days since last rain",
    "month": "Month", "doy_sin": "Time of year", "doy_cos": "Time of year", "dow": "Day of week",
    "lat": "Location (latitude)", "lon": "Location (longitude)", "county": "County",
    "water_body_class": "Water body class", "water_body_type": "Water body type",
    "regional_board": "Regional water board",
}


class StationNotFound(KeyError):
    pass


def _num(v, nd=1):
    return None if pd.isna(v) else round(float(v), nd)


class Predictor:
    """Loads the model and supporting data once; predicts per request."""

    def __init__(self):
        art = joblib.load(config.MODEL_PATH)
        self.model = art["model"]
        self.threshold = art["threshold"]
        self.bands = art["risk_bands"]
        self.categories = art["categories"]
        self.model_info = {k: art[k] for k in ["trained_on", "threshold", "base_rate", "test_metrics"]}

        self.station_days = pd.read_parquet(config.STATION_DAY_PARQUET)
        cells = pd.read_parquet(config.STATION_CELLS_PARQUET)
        self.rain = pd.read_parquet(config.RAINFALL_PARQUET)
        sd = self.station_days.sort_values(["station_id", "sample_date"]).reset_index(drop=True)
        sd["rain_3d"] = sample_rain(sd, cells, build_rain_features(self.rain))
        self.history = build_history(sd, *history_priors(sd))
        self.visits = self.station_days[["station_id", "sample_date"]].sort_values("sample_date")
        self.data_end = self.station_days["sample_date"].max()

        stations = pd.read_parquet(config.STATIONS_PARQUET)
        self.static = station_static(stations, cells).set_index("station_id")
        self.stations = stations.merge(cells[["station_id", "cell_id", "cell_lat", "cell_lon"]],
                                       on="station_id", how="left").set_index("station_id")
        self.cells = cells.drop_duplicates("cell_id")[["cell_id", "cell_lat", "cell_lon"]]
        self.rain_archive_end = self.rain["date"].max()
        self._forecast: tuple[float, pd.DataFrame] | None = None
        self._batch_cache: dict = {}

    # ------------------------------------------------------------------ lookup
    @cached_property
    def station_table(self) -> pd.DataFrame:
        t = self.stations[["station_name", "beach_name", "county", "first_sample",
                           "last_sample", "n_sample_days"]].copy()
        t[["lat", "lon"]] = self.static[["lat", "lon"]]
        t["search"] = (t["beach_name"].fillna("") + " " + t["station_name"].astype(str) + " "
                       + t["county"].astype(str)).str.lower()
        t["active"] = t["last_sample"] >= self.data_end - pd.Timedelta(days=ACTIVE_WITHIN_DAYS)
        return t

    def search(self, q: str | None = None, county: str | None = None,
               active_only: bool = False, limit: int = 50) -> list[dict]:
        t = self.station_table
        if q:
            for word in q.lower().split():
                t = t[t["search"].str.contains(word, regex=False)]
        if county:
            t = t[t["county"].astype(str).str.lower() == county.lower()]
        if active_only:
            t = t[t["active"]]
        t = t.sort_values(["beach_name", "station_name"]).head(limit)
        return [self._station_dict(sid, row) for sid, row in t.iterrows()]

    def station(self, station_id: int) -> dict:
        if station_id not in self.station_table.index:
            raise StationNotFound(station_id)
        return self._station_dict(station_id, self.station_table.loc[station_id])

    @staticmethod
    def _station_dict(sid, row) -> dict:
        return {
            "station_id": int(sid),
            "beach_name": row["beach_name"],
            "station_name": str(row["station_name"]),
            "county": str(row["county"]),
            "lat": _num(row["lat"], 5),
            "lon": _num(row["lon"], 5),
            "first_sample": str(row["first_sample"].date()),
            "last_sample": str(row["last_sample"].date()),
            "n_samples": int(row["n_sample_days"]),
            "active": bool(row["active"]),
        }

    # ------------------------------------------------------------------ rain
    def _forecasts(self) -> tuple[pd.DataFrame, str]:
        """Rain for days after the local archive, for every cell, cached.

        1. forecast server (recent days + 3-day forecast)
        2. if unreachable: archive server (recent observed days, no future days)
        3. if both fail: empty -> those days' rain is missing, and responses warn
        Failures are cached for a few minutes so requests don't each wait on timeouts.
        """
        if self._forecast and time.time() - self._forecast[0] < self._forecast[2]:
            return self._forecast[1], self._forecast[3]
        today = pd.Timestamp.today().normalize()
        try:
            fc, src, ttl = fetch_forecast_many(self.cells), "open_meteo_forecast", FORECAST_TTL_SECONDS
        except requests.RequestException as e:
            log.warning("Forecast server unavailable (%s); falling back to archive server", e)
            try:
                start = (self.rain_archive_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                fc = fetch_archive_many(self.cells, start, today.strftime("%Y-%m-%d"))
                src, ttl = "open_meteo_archive_recent", RETRY_FAILED_SECONDS
            except requests.RequestException as e2:
                log.warning("Archive server also unavailable (%s); recent rain missing", e2)
                fc = pd.DataFrame(columns=["cell_id", "date", "precip_mm"])
                src, ttl = "unavailable", RETRY_FAILED_SECONDS
        fc = fc.dropna(subset=["precip_mm"])
        self._forecast = (time.time(), fc, ttl, src)
        self._batch_cache.clear()  # rain source changed -> recompute the map
        return fc, src

    def _rain_frame(self, cell_ids, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, str]:
        """Daily rain for cells over [start, end]; local archive topped up with live data."""
        cell_ids = list(pd.unique(pd.Series(cell_ids)))
        r = self.rain[self.rain["cell_id"].isin(cell_ids) & self.rain["date"].between(start, end)]
        r = r[["cell_id", "date", "precip_mm"]]
        source = "era5_archive"
        if end > self.rain_archive_end:
            fc, src = self._forecasts()
            fc = fc[fc["cell_id"].isin(cell_ids) & (fc["date"] > self.rain_archive_end)
                    & (fc["date"] <= end)]
            r = pd.concat([r, fc], ignore_index=True)
            source = f"era5_archive+{src}"
            # days with no data at all must stay missing (not silently become "dry")
            days = pd.date_range(max(start, self.rain_archive_end + pd.Timedelta(days=1)), end)
            full = pd.MultiIndex.from_product([cell_ids, days], names=["cell_id", "date"])
            have = pd.MultiIndex.from_frame(r[["cell_id", "date"]])
            gaps = full.difference(have)
            if len(gaps):
                r = pd.concat([r, gaps.to_frame(index=False).assign(precip_mm=np.nan)],
                              ignore_index=True)
        return r.sort_values(["cell_id", "date"]), source

    @staticmethod
    def rain_warning(source: str) -> str | None:
        if "unavailable" in source:
            return ("Live rain data is unavailable right now, so rain after "
                    "the stored archive is missing; this prediction may underestimate risk.")
        if "archive_recent" in source:
            return "Weather forecast service is unavailable; using recent observed rain only (no forecast)."
        return None

    def _rain_features(self, cell_ids, date: pd.Timestamp) -> tuple[pd.DataFrame, str]:
        r, source = self._rain_frame(cell_ids, date - pd.Timedelta(days=400),
                                     date - pd.Timedelta(days=1))
        # a row for day D itself (its own rain is never used by the features)
        day = pd.DataFrame({"cell_id": pd.unique(pd.Series(cell_ids)), "date": date,
                            "precip_mm": np.nan})
        r = pd.concat([r, day], ignore_index=True).drop_duplicates(["cell_id", "date"])
        rf = build_rain_features(r)
        return rf[rf["date"] == date].drop(columns="date").set_index("cell_id"), source

    # ------------------------------------------------------------------ features
    def _features_batch(self, station_ids: list[int], date: pd.Timestamp) -> tuple[pd.DataFrame, str]:
        ids = list(station_ids)
        q = pd.DataFrame({"station_id": ids, "sample_date": date})
        X = attach_history(q, self.history).reset_index(drop=True)

        prev = (self.visits[self.visits["sample_date"] < date]
                .groupby("station_id")["sample_date"].max())
        X["days_since_prev_visit"] = (date - q["station_id"].map(prev)).dt.days

        st = self.static.loc[ids].reset_index()
        rain, source = self._rain_features(st["cell_id"], date)
        X = pd.concat([X, rain.loc[st["cell_id"]].reset_index(drop=True)], axis=1)
        X = X.join(calendar_features(q["sample_date"]))
        for c in ["lat", "lon"] + CATEGORICAL_COLS:
            X[c] = st[c].to_numpy()
        for c in CATEGORICAL_COLS:
            X[c] = pd.Categorical(X[c].astype(str), categories=self.categories[c])
        return X[FEATURE_COLS], source

    def features(self, station_id: int, date: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
        if station_id not in self.static.index:
            raise StationNotFound(station_id)
        X, source = self._features_batch([station_id], pd.Timestamp(date))
        return X, {"rain_source": source}

    # ------------------------------------------------------------------ predict
    def _check_date(self, date) -> pd.Timestamp:
        today = pd.Timestamp.today().normalize()
        date = today if date is None else pd.Timestamp(date).normalize()
        latest = today + pd.Timedelta(days=MAX_DAYS_AHEAD)
        if date < pd.Timestamp(config.MIN_DATE) or date > latest:
            raise ValueError(f"date must be between {config.MIN_DATE} and {latest.date()}")
        return date

    def risk_level(self, p: float) -> str:
        if p >= self.bands["high_from"]:
            return "High"
        if p >= self.bands["low_below"]:
            return "Moderate"
        return "Low"

    def explain(self, X: pd.DataFrame, top: int = 5) -> list[dict]:
        """Per-feature contributions (SHAP values from LightGBM, in log-odds)."""
        contrib = self.model.predict(X, pred_contrib=True)[0]
        return self._explain_row(X.iloc[0], contrib, top)

    @staticmethod
    def _explain_row(features: pd.Series, contrib: np.ndarray, top: int = 5) -> list[dict]:
        contrib = contrib[:-1]  # Last column is the base value.
        order = np.argsort(-np.abs(contrib))[:top]
        out = []
        for i in order:
            name = FEATURE_COLS[i]
            v = features[name]
            out.append({
                "feature": name,
                "description": FEATURE_LABELS.get(name, name),
                "value": None if pd.isna(v) else (str(v) if name in CATEGORICAL_COLS else round(float(v), 3)),
                "effect": "raises risk" if contrib[i] > 0 else "lowers risk",
                "contribution": round(float(contrib[i]), 3),
            })
        return out

    def predict(self, station_id: int, date: str | pd.Timestamp | None = None) -> dict:
        date = self._check_date(date)
        X, meta = self.features(station_id, date)
        p = float(self.model.predict_proba(X)[0, 1])
        return self._prediction(station_id, date, X.iloc[0], p, meta["rain_source"], self.explain(X))

    def predict_many(self, station_ids: list[int], date=None) -> list[dict]:
        """Score and explain a beach's matched stations in one feature batch."""
        date = self._check_date(date)
        if not station_ids:
            return []
        for sid in station_ids:
            if sid not in self.static.index:
                raise StationNotFound(sid)
        X, rain_source = self._features_batch(station_ids, date)
        probabilities = self.model.predict_proba(X)[:, 1]
        contributions = self.model.predict(X, pred_contrib=True)
        predictions = []
        for sid, (_, features), probability, contrib in zip(
            station_ids, X.iterrows(), probabilities, contributions, strict=True
        ):
            factors = self._explain_row(features, contrib)
            predictions.append(self._prediction(sid, date, features, float(probability), rain_source, factors))
        return predictions

    def _prediction(self, station_id: int, date: pd.Timestamp, f: pd.Series, p: float,
                    rain_source: str, factors: list[dict]) -> dict:

        warnings = []
        station = self.station(station_id)
        dslr = f["days_since_last_result"]
        if not station["active"] and date > pd.Timestamp(station["last_sample"]):
            warnings.append(f"This station has not been sampled since {station['last_sample']} "
                            "(likely discontinued); its history is old, so treat this prediction with caution.")
        elif pd.isna(dslr):
            warnings.append("No earlier lab results for this station; prediction relies on rain, season and location.")
        rain_warning = self.rain_warning(rain_source)
        if rain_warning:
            warnings.append(rain_warning)
        if dslr > STALE_HISTORY_DAYS and station["active"]:
            warnings.append(f"Latest known lab result is {int(dslr)} days old (dataset ends "
                            f"{self.data_end.date()}); station history may be out of date.")

        return {
            "station": station,
            "date": str(date.date()),
            "probability": round(p, 4),
            "risk_level": self.risk_level(p),
            "exceed_predicted": p >= self.threshold,
            "threshold": round(self.threshold, 4),
            "context": {
                "last_known_result_date": (None if pd.isna(dslr)
                                           else str((date - pd.Timedelta(days=int(dslr))).date())),
                "last_known_result_exceeded": None if pd.isna(f["last_exceed"]) else bool(f["last_exceed"]),
                "exceedances_in_last_5_samples": (_num(f["roll5_exceed_rate"] * 5, 0)
                                                  if pd.notna(f["roll5_exceed_rate"]) else None),
                "station_long_run_exceed_rate": _num(f["hist_exceed_rate"], 3),
                "rain_yesterday_mm": _num(f["rain_1d"]),
                "rain_prev_3_days_mm": _num(f["rain_3d"]),
                "days_since_rain": None if pd.isna(f["days_since_rain"]) else int(f["days_since_rain"]),
                "rain_source": rain_source,
            },
            "top_factors": factors,
            "warnings": warnings,
        }

    def predict_all(self, date=None, active_only: bool = True) -> dict:
        """Risk for every (active) station on a date, for the map. Cached per date."""
        date = self._check_date(date)
        key = (date, active_only)
        hit = self._batch_cache.get(key)
        if hit and time.time() - hit[0] < hit[2]:
            return hit[1]

        t = self.station_table
        t = t[t["active"]] if active_only else t
        X, source = self._features_batch(list(t.index), date)
        p = self.model.predict_proba(X)[:, 1]
        rows = []
        for (sid, s), prob, r3 in zip(t.iterrows(), p, X["rain_3d"]):
            rows.append({
                "station_id": int(sid), "beach_name": s["beach_name"],
                "station_name": str(s["station_name"]), "county": str(s["county"]),
                "lat": _num(s["lat"], 5), "lon": _num(s["lon"], 5),
                "probability": round(float(prob), 4), "risk_level": self.risk_level(prob),
                "rain_prev_3_days_mm": _num(r3),
            })
        counts = pd.Series([r["risk_level"] for r in rows]).value_counts()
        out = {
            "date": str(date.date()),
            "data_through": str(self.data_end.date()),
            "rain_source": source,
            "warning": self.rain_warning(source),
            "counts": {k: int(counts.get(k, 0)) for k in ["High", "Moderate", "Low"]},
            "stations": rows,
        }
        # a map built with degraded rain data is only kept briefly, so it refreshes
        # soon after the weather service recovers
        ttl = RETRY_FAILED_SECONDS if out["warning"] else BATCH_CACHE_SECONDS
        self._batch_cache[key] = (time.time(), out, ttl)
        return out

    # ------------------------------------------------------------------ detail data
    def rain_window(self, station_id: int, date=None, before: int = 14, after: int = 2) -> dict:
        """Daily rain around the prediction date for the station's cell."""
        date = self._check_date(date)
        if station_id not in self.static.index:
            raise StationNotFound(station_id)
        cell = self.static.loc[station_id, "cell_id"]
        today = pd.Timestamp.today().normalize()
        end = min(date + pd.Timedelta(days=after), today + pd.Timedelta(days=MAX_DAYS_AHEAD))
        r, source = self._rain_frame([cell], date - pd.Timedelta(days=before), end)
        return {
            "date": str(date.date()),
            "source": source,
            "days": [{"date": str(d.date()), "precip_mm": _num(v),
                      "forecast": bool(d > today) or (d == today)}
                     for d, v in zip(r["date"], r["precip_mm"])],
        }

    def recent_samples(self, station_id: int, date=None, n: int = 12) -> dict:
        """The station's most recent lab samples before `date` (and whether each
        result would already be known on that date)."""
        date = self._check_date(date)
        if station_id not in self.static.index:
            raise StationNotFound(station_id)
        s = self.station_days[(self.station_days["station_id"] == station_id)
                              & (self.station_days["sample_date"] < date)].tail(n)
        lag = pd.Timedelta(days=config.LAB_LAG_DAYS)
        return {
            "date": str(date.date()),
            "samples": [{
                "date": str(r.sample_date.date()),
                "exceeded": bool(r.exceed),
                "known": bool(r.sample_date <= date - lag),
                "enterococcus": _num(r.ent, 0), "total_coliform": _num(r.tc, 0),
                "fecal_coliform": _num(r.fc, 0), "e_coli": _num(r.ec, 0),
            } for r in s.itertuples()],
        }


if __name__ == "__main__":
    import json
    sid = int(sys.argv[1]) if len(sys.argv) > 1 else 295
    d = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(Predictor().predict(sid, d), indent=2, default=str))
