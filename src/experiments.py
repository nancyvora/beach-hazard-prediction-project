"""Feature experiments: which new feature groups improve validation PR-AUC?

Candidate groups are built on top of features.parquet and evaluated on the
VALIDATION years only (test years stay untouched). Every group respects the
same leakage rules as src/features.py (lab results known only after 2 days,
rain only from days before D).

Usage: python -m src.experiments
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config
from src.features import FEATURE_COLS, TARGET

LAG = pd.Timedelta(days=config.LAB_LAG_DAYS)
BASE_PARAMS = dict(objective="binary", learning_rate=0.05, n_estimators=3000,
                   num_leaves=127, min_child_samples=50, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1)


def asof(q: pd.DataFrame, table: pd.DataFrame, by: str, cols: list[str],
         tolerance: pd.Timedelta | None = None) -> pd.DataFrame:
    """Attach the latest `table` row (by group) dated <= D - LAB_LAG."""
    left = q[[by, "sample_date"]].copy()
    left["_key"] = left["sample_date"] - LAG
    left["_order"] = np.arange(len(left))
    right = table[[by, "date"] + cols].sort_values("date")
    m = pd.merge_asof(left.sort_values("_key"), right, left_on="_key", right_on="date",
                      by=by, direction="backward", tolerance=tolerance)
    m = m.sort_values("_order")
    m["_age"] = (m["sample_date"] - m["date"]).dt.days
    return m.set_index(q.index)[cols + ["_age"]]


# --------------------------------------------------------------------------- A
def group_neighbors(sd: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    sd = sd.assign(ent_log=np.log10(sd["ent"].clip(lower=1)))
    out = pd.DataFrame(index=f.index)

    # same beach (all its stations), most recent known sampling day + 14-day window
    b = (sd.groupby(["beach_id", "sample_date"])
         .agg(n=("exceed", "size"), ex=("exceed", "sum"), entmax=("ent_log", "max"))
         .reset_index().sort_values(["beach_id", "sample_date"]))
    b["beach_last_rate"] = b["ex"] / b["n"]
    roll = (b.set_index("sample_date").groupby("beach_id")[["n", "ex"]]
            .rolling("14D").sum().reset_index())
    b["beach_14d_rate"] = (roll["ex"] / roll["n"]).to_numpy()
    b["beach_14d_n"] = roll["n"].to_numpy()
    b = b.rename(columns={"sample_date": "date", "entmax": "beach_last_entmax"})
    a = asof(f, b, "beach_id", ["beach_last_rate", "beach_last_entmax", "beach_14d_rate", "beach_14d_n"])
    out = out.join(a.rename(columns={"_age": "beach_days_since"}))

    # county-wide, 7-day window ending at the latest known day
    c = (sd.groupby(["county_name", "sample_date"])
         .agg(n=("exceed", "size"), ex=("exceed", "sum")).reset_index()
         .sort_values(["county_name", "sample_date"]))
    roll = (c.set_index("sample_date").groupby("county_name")[["n", "ex"]]
            .rolling("7D").sum().reset_index())
    c["county_7d_rate"] = (roll["ex"] / roll["n"]).to_numpy()
    c["county_7d_n"] = roll["n"].to_numpy()
    c = c.rename(columns={"sample_date": "date"})
    a = asof(f, c, "county_name", ["county_7d_rate", "county_7d_n"], tolerance=pd.Timedelta(days=14))
    return out.join(a.drop(columns="_age"))


# --------------------------------------------------------------------------- B
def group_station_extra(sd: pd.DataFrame, f: pd.DataFrame, prior_wet: float) -> pd.DataFrame:
    h = sd.sort_values(["station_id", "sample_date"]).copy()
    h["ent_log"] = np.log10(h["ent"].clip(lower=1))
    g = h.groupby("station_id")["ent_log"]
    h["ent_mean3"] = g.transform(lambda s: s.rolling(3, min_periods=1).mean())
    h["ent_max3"] = g.transform(lambda s: s.rolling(3, min_periods=1).max())

    # how often THIS station fails after rain (rain_3d >= 10 mm), smoothed
    wet = (h["rain_3d"] >= 10).astype(int)
    gw = h.assign(wet=wet, wet_ex=wet * h["exceed"]).groupby("station_id")
    cw, cwe = gw["wet"].cumsum(), gw["wet_ex"].cumsum()
    k = config.PRIOR_STRENGTH
    h["wet_exceed_rate"] = (cwe + prior_wet * k) / (cw + k)
    h["n_wet_samples"] = cw
    h = h.rename(columns={"sample_date": "date"})
    a = asof(f, h, "station_id", ["ent_mean3", "ent_max3", "wet_exceed_rate", "n_wet_samples"])
    return a.drop(columns="_age")


# --------------------------------------------------------------------------- C
def group_rain_timing(f: pd.DataFrame) -> pd.DataFrame:
    rain = pd.read_parquet(config.RAINFALL_PARQUET).sort_values(["cell_id", "date"])
    g = rain.groupby("cell_id")["precip_mm"]
    rain["cum"] = g.transform(lambda s: s.fillna(0).cumsum())          # through day d
    rain["rain_14d"] = g.transform(lambda s: s.shift(1).rolling(14).sum())
    wet_date = rain["date"].where(rain["precip_mm"] >= config.WET_DAY_MM)
    prev_wet = wet_date.groupby(rain["cell_id"]).transform(lambda s: s.ffill().shift(1))
    gap = (rain["date"] - prev_wet).dt.days.where(wet_date.notna())    # dry days before this wet day
    rain["dry_before_rain"] = gap.groupby(rain["cell_id"]).transform(lambda s: s.ffill().shift(1))

    look = rain.set_index(["cell_id", "date"])
    D = f["sample_date"]
    hist_date = D - pd.to_timedelta(f["days_since_last_result"], unit="D")
    start = np.maximum(hist_date.fillna(D - pd.Timedelta(days=31)), D - pd.Timedelta(days=31))
    cum_end = look["cum"].reindex(pd.MultiIndex.from_arrays([f["cell_id"], D - pd.Timedelta(days=1)])).to_numpy()
    cum_start = look["cum"].reindex(pd.MultiIndex.from_arrays([f["cell_id"], start])).to_numpy()
    out = pd.DataFrame(index=f.index)
    out["rain_since_last_result"] = cum_end - cum_start
    idx = pd.MultiIndex.from_arrays([f["cell_id"], D])
    out["rain_14d"] = look["rain_14d"].reindex(idx).to_numpy()
    out["dry_before_rain"] = look["dry_before_rain"].reindex(idx).to_numpy()
    return out


# --------------------------------------------------------------------------- eval
def evaluate(f: pd.DataFrame, cols: list[str], params=None, seeds=(42, 7)) -> tuple[float, int]:
    params = params or BASE_PARAMS
    tr, va = f[f["split"] == "train"], f[f["split"] == "valid"]
    aps, iters = [], []
    for s in seeds:
        m = lgb.LGBMClassifier(**params, random_state=s)
        m.fit(tr[cols], tr[TARGET], eval_set=[(va[cols], va[TARGET])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        aps.append(average_precision_score(va[TARGET], m.predict_proba(va[cols])[:, 1]))
        iters.append(m.best_iteration_)
    return float(np.mean(aps)), int(np.mean(iters))


def main():
    t0 = time.time()
    f = pd.read_parquet(config.FEATURES_PARQUET)
    sd = pd.read_parquet(config.STATION_DAY_PARQUET)
    stations = pd.read_parquet(config.STATIONS_PARQUET)
    county_map = stations.set_index("station_id")["county"].astype(str)
    sd["county_name"] = sd["station_id"].map(county_map)
    f["county_name"] = f["station_id"].map(county_map)
    sd = sd.merge(f[["station_id", "sample_date", "rain_3d"]], on=["station_id", "sample_date"])

    tr_mask = sd["sample_date"] <= config.TRAIN_END
    prior_wet = sd.loc[tr_mask & (sd["rain_3d"] >= 10), "exceed"].mean()

    print("Building candidate feature groups ...")
    A = group_neighbors(sd, f)
    B = group_station_extra(sd, f, prior_wet)
    C = group_rain_timing(f)
    f = pd.concat([f, A, B, C], axis=1)
    f["station_cat"] = f["station_id"].astype("category")
    groups = {
        "A neighbors": list(A.columns),
        "B station extra": list(B.columns),
        "C rain timing": list(C.columns),
        "D station id": ["station_cat"],
    }
    print(f"  done in {time.time() - t0:.0f}s; missing share:")
    print(f[[c for g in groups.values() for c in g]].isna().mean().round(3).to_string(), "\n")

    rows = []
    base, it = evaluate(f, FEATURE_COLS)
    rows.append(("baseline (current 29 features)", base, base, it))
    print(f"baseline valid PR-AUC {base:.4f}")
    for name, cols in groups.items():               # each group alone on top of baseline
        ap, it = evaluate(f, FEATURE_COLS + cols)
        rows.append((f"+ {name}", ap, ap - base, it))
        print(f"+ {name:<18} {ap:.4f} ({ap - base:+.4f})")

    keep = [n for n, ap, d, _ in rows[1:] if d > 0.002]   # beats noise threshold
    keep_cols = FEATURE_COLS + [c for n in keep for c in groups[n.removeprefix('+ ')]]
    ap_all, it = evaluate(f, keep_cols)
    rows.append((f"combined: {', '.join(k[2:] for k in keep)}", ap_all, ap_all - base, it))
    print(f"combined {keep}: {ap_all:.4f} ({ap_all - base:+.4f})")

    # leave-one-out on the combined set (is every kept group still pulling weight?)
    for n in keep:
        cols = [c for c in keep_cols if c not in groups[n.removeprefix('+ ')]]
        ap, _ = evaluate(f, cols)
        rows.append((f"combined minus {n[2:]}", ap, ap - base, 0))
        print(f"combined minus {n[2:]:<16} {ap:.4f}")

    pd.DataFrame(rows, columns=["experiment", "valid_pr_auc", "delta_vs_baseline", "trees"]) \
        .to_csv(config.ROOT / "reports" / "experiments_features.csv", index=False)
    f.to_parquet(config.DATA_PROCESSED / "features_experiment.parquet", index=False)
    print(f"\nDone in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- round 2
CV_FOLDS = [("2017-12-31", "2019-12-31"), ("2019-12-31", "2021-12-31"), ("2021-12-31", "2023-12-31")]


def recency_weights(dates: pd.Series, half_life_years: float | None) -> np.ndarray | None:
    if not half_life_years:
        return None
    age = (dates.max() - dates).dt.days / 365.25
    return (0.5 ** (age / half_life_years)).to_numpy()


def evaluate_cv(f, cols, params=None, half_life=None, seed=42) -> tuple[float, list, int]:
    """Rolling-origin CV: mean PR-AUC over three 2-year validation windows."""
    params = params or BASE_PARAMS
    aps, iters = [], []
    for train_end, valid_end in CV_FOLDS:
        tr = f[f["sample_date"] <= train_end]
        va = f[(f["sample_date"] > train_end) & (f["sample_date"] <= valid_end)]
        m = lgb.LGBMClassifier(**params, random_state=seed)
        m.fit(tr[cols], tr[TARGET], sample_weight=recency_weights(tr["sample_date"], half_life),
              eval_set=[(va[cols], va[TARGET])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        aps.append(average_precision_score(va[TARGET], m.predict_proba(va[cols])[:, 1]))
        iters.append(m.best_iteration_)
    return float(np.mean(aps)), [round(a, 4) for a in aps], int(np.mean(iters))


def round2():
    t0 = time.time()
    f = pd.read_parquet(config.DATA_PROCESSED / "features_experiment.parquet")
    f = f[f["split"] != "test"].reset_index(drop=True)          # test years never touched
    f["station_cat"] = f["station_id"].astype("category")
    groups = {
        "A neighbors": ["beach_last_rate", "beach_last_entmax", "beach_14d_rate", "beach_14d_n",
                        "beach_days_since", "county_7d_rate", "county_7d_n"],
        "B station extra": ["ent_mean3", "ent_max3", "wet_exceed_rate", "n_wet_samples"],
        "C rain timing": ["rain_since_last_result", "rain_14d", "dry_before_rain"],
        "D station id": ["station_cat"],
    }
    rows = []

    def log(name, res, extra=""):
        rows.append({"experiment": name, "cv_pr_auc": round(res[0], 4), "folds": res[1],
                     "trees": res[2], "note": extra})
        print(f"{name:<44} {res[0]:.4f}  folds {res[1]}  trees {res[2]} {extra}", flush=True)

    base = evaluate_cv(f, FEATURE_COLS)
    log("baseline (29 features)", base)
    gains = {}
    for name, cols in groups.items():
        r = evaluate_cv(f, FEATURE_COLS + cols)
        gains[name] = r[0] - base[0]
        log(f"+ {name}", r, f"({gains[name]:+.4f})")

    keep = [n for n, g in gains.items() if g > 0.002]
    cols = FEATURE_COLS + [c for n in keep for c in groups[n]]
    best = evaluate_cv(f, cols)
    log(f"combined {keep}", best)

    # recency weighting
    best_hl = None
    for hl in [5, 10]:
        r = evaluate_cv(f, cols, half_life=hl)
        log(f"  recency weight, half-life {hl}y", r)
        if r[0] > best[0] + 0.002:
            best, best_hl = r, hl

    # hyperparameter search (random, fixed seed)
    rng = np.random.default_rng(0)
    best_params = dict(BASE_PARAMS)
    for i in range(10):
        p = dict(BASE_PARAMS,
                 learning_rate=float(rng.choice([0.02, 0.03, 0.05])),
                 num_leaves=int(rng.choice([31, 63, 127, 255])),
                 min_child_samples=int(rng.choice([20, 50, 100, 300, 600])),
                 colsample_bytree=float(rng.choice([0.5, 0.7, 0.9])),
                 subsample=float(rng.choice([0.7, 0.9])),
                 reg_lambda=float(rng.choice([0.0, 1.0, 5.0, 20.0])),
                 min_split_gain=float(rng.choice([0.0, 0.01, 0.1])))
        r = evaluate_cv(f, cols, params=p, half_life=best_hl)
        short = {k: p[k] for k in ["learning_rate", "num_leaves", "min_child_samples",
                                   "colsample_bytree", "subsample", "reg_lambda", "min_split_gain"]}
        log(f"  tune #{i + 1}", r, str(short))
        if r[0] > best[0]:
            best, best_params = r, p

    print(f"\nBEST: cv PR-AUC {best[0]:.4f} (baseline {base[0]:.4f}, {best[0] - base[0]:+.4f})")
    print(f"  groups kept: {keep}  half-life: {best_hl}")
    print(f"  params: { {k: best_params[k] for k in ['learning_rate', 'num_leaves', 'min_child_samples', 'colsample_bytree', 'subsample', 'reg_lambda', 'min_split_gain']} }")
    pd.DataFrame(rows).to_csv(config.ROOT / "reports" / "experiments_cv.csv", index=False)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import sys
    round2() if "round2" in sys.argv else main()
