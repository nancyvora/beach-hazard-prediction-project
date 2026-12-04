"""Train and evaluate models with a time-based split.

  train  2000-2021   fit models
  valid  2022-2023   pick model / hyperparameters / decision threshold
  test   2024-2026   scored once, at the end, with the chosen model

Models
  1. Baseline "repeat last known result" (binary) and "station historical rate" (score)
  2. Logistic regression (imputed + scaled numerics, one-hot categoricals)
  3. LightGBM (small hyperparameter search, early stopping on validation PR-AUC)

Main metric: PR-AUC (average precision). At the chosen threshold: precision, recall.

Outputs
  models/model.joblib     deployment model (refit on all years) + threshold + metadata
  reports/metrics.json    all scores
  reports/figures/1x_*.png  PR curves, calibration, feature importance

Usage: python -m src.train
"""
import json
import time

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, TARGET

SEED = 42
LGB_BASE = dict(
    objective="binary", learning_rate=0.05, n_estimators=3000,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, verbose=-1, n_jobs=-1,
)
# Candidates compared on validation. The last one won a 10-config random search
# with rolling 3-fold time CV in src/experiments.py (round2).
LGB_GRID = [
    dict(num_leaves=63, min_child_samples=100),
    dict(num_leaves=127, min_child_samples=50),
    dict(num_leaves=127, min_child_samples=600, colsample_bytree=0.5, subsample=0.7,
         reg_lambda=20.0),
]

# chart style (matches the EDA notebook)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


# --------------------------------------------------------------------------- helpers
def load():
    f = pd.read_parquet(config.FEATURES_PARQUET)
    return {s: f[f["split"] == s].reset_index(drop=True) for s in ["train", "valid", "test"]}


def scores(y, p, threshold=None) -> dict:
    out = {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, np.clip(p, 0, 1)),
        "base_rate": float(np.mean(y)),
    }
    if threshold is not None:
        pred = (p >= threshold).astype(int)
        out.update(
            threshold=float(threshold),
            precision=precision_score(y, pred, zero_division=0),
            recall=recall_score(y, pred),
            f1=f1_score(y, pred),
            accuracy=accuracy_score(y, pred),
            flagged_share=float(pred.mean()),
        )
    return {k: round(float(v), 4) for k, v in out.items()}


def binary_scores(y, pred) -> dict:
    return {
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "flagged_share": round(float(np.mean(pred)), 4),
    }


def threshold_for_recall(y, p, target: float) -> float:
    """Highest threshold whose recall is still >= target (max precision at that recall)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target)[0]
    return float(thr[ok[-1]])


def threshold_max_f1(y, p) -> float:
    """Threshold with the best F1 (balance of precision and recall)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def choose_threshold(y, p) -> float:
    if config.THRESHOLD_RULE == "max_f1":
        return threshold_max_f1(y, p)
    return threshold_for_recall(y, p, config.TARGET_RECALL)


def make_logreg() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL_COLS),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def fit_lgb(params, X_tr, y_tr, X_va=None, y_va=None) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(**{**LGB_BASE, **params})
    if X_va is None:
        m.fit(X_tr, y_tr)
    else:
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    return m


# --------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    d = load()
    X = {s: d[s][FEATURE_COLS] for s in d}
    y = {s: d[s][TARGET].to_numpy() for s in d}
    for s in d:
        print(f"{s:<6}{len(d[s]):>9,} rows  exceed {y[s].mean():.1%}")
    metrics: dict = {"valid": {}, "test": {}}

    # ---- 1. baselines
    for s in ["valid", "test"]:
        persist = d[s]["last_exceed"].fillna(0).to_numpy()
        metrics[s]["baseline_last_result"] = binary_scores(y[s], persist)
        metrics[s]["baseline_station_rate"] = scores(y[s], d[s]["hist_exceed_rate"].fillna(0).to_numpy())

    # ---- 2. logistic regression
    print("\nFitting logistic regression ...")
    logreg = make_logreg().fit(X["train"], y["train"])
    p_lr = {s: logreg.predict_proba(X[s])[:, 1] for s in ["valid", "test"]}

    # ---- 3. LightGBM search on validation PR-AUC
    print("Fitting LightGBM configs ...")
    best = None
    for params in LGB_GRID:
        m = fit_lgb(params, X["train"], y["train"], X["valid"], y["valid"])
        ap = average_precision_score(y["valid"], m.predict_proba(X["valid"])[:, 1])
        print(f"  {params}  best_iter={m.best_iteration_}  valid PR-AUC={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, params, m)
    _, best_params, lgbm = best
    best_iter = int(lgbm.best_iteration_)
    p_gb = {s: lgbm.predict_proba(X[s])[:, 1] for s in ["valid", "test"]}

    # ---- thresholds chosen on validation only
    thr_lr = choose_threshold(y["valid"], p_lr["valid"])
    thr_gb = choose_threshold(y["valid"], p_gb["valid"])
    for s in ["valid", "test"]:
        metrics[s]["logistic_regression"] = scores(y[s], p_lr[s], thr_lr)
        metrics[s]["lightgbm"] = scores(y[s], p_gb[s], thr_gb)

    # recall the model gets at the baseline's precision (a like-for-like comparison)
    for s in ["valid", "test"]:
        prec, rec, _ = precision_recall_curve(y[s], p_gb[s])
        bp = metrics[s]["baseline_last_result"]["precision"]
        metrics[s]["lightgbm_recall_at_baseline_precision"] = round(float(rec[prec >= bp].max()), 4)

    print_table(metrics)

    # ---- plots
    plot_pr(y, {"LightGBM": p_gb, "Logistic regression": p_lr,
                "Station historical rate": {s: d[s]["hist_exceed_rate"].fillna(0).to_numpy()
                                            for s in ["valid", "test"]}},
            metrics, thr_gb, p_gb)
    plot_calibration(y["test"], p_gb["test"])
    importance = plot_importance(lgbm)

    # ---- deployment model: same settings, refit on all years (no early stopping)
    print("\nRefitting LightGBM on all years for deployment ...")
    X_all = pd.concat([X["train"], X["valid"], X["test"]], ignore_index=True)
    y_all = np.concatenate([y["train"], y["valid"], y["test"]])
    final = fit_lgb({**best_params, "n_estimators": best_iter}, X_all, y_all)

    base_rate = float(y["train"].mean())
    artifact = {
        "model": final,
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "categories": {c: list(X_all[c].cat.categories) for c in CATEGORICAL_COLS},
        "threshold": thr_gb,
        # risk bands for the API: below the average rate = Low, up to threshold = Moderate
        "risk_bands": {"low_below": base_rate, "high_from": thr_gb},
        "base_rate": base_rate,
        "params": {**LGB_BASE, **best_params, "n_estimators": best_iter},
        "trained_on": f"{d['train']['sample_date'].min().date()} to "
                      f"{d['test']['sample_date'].max().date()}",
        "test_metrics": metrics["test"]["lightgbm"],
    }
    config.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, config.MODEL_PATH)

    metrics["chosen"] = {"model": "lightgbm", "params": best_params, "best_iteration": best_iter,
                         "threshold": round(thr_gb, 4), "threshold_rule": config.THRESHOLD_RULE,
                         "target_recall": config.TARGET_RECALL}
    metrics["feature_importance_gain_share"] = importance.round(4).to_dict()
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {config.MODEL_PATH}\nSaved {config.METRICS_PATH}")
    print(f"Done in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- reporting
def print_table(m: dict) -> None:
    rows = []
    for s in ["valid", "test"]:
        b = m[s]["baseline_last_result"]
        rows.append([s, "Baseline: repeat last result", None, None, b["precision"], b["recall"], b["f1"], b["accuracy"], b["flagged_share"]])
        r = m[s]["baseline_station_rate"]
        rows.append([s, "Baseline: station hist. rate", r["pr_auc"], r["roc_auc"], None, None, None, None, None])
        for name, key in [("Logistic regression", "logistic_regression"), ("LightGBM", "lightgbm")]:
            r = m[s][key]
            rows.append([s, name, r["pr_auc"], r["roc_auc"], r["precision"], r["recall"], r["f1"], r["accuracy"], r["flagged_share"]])
    t = pd.DataFrame(rows, columns=["split", "model", "PR-AUC", "ROC-AUC", "precision", "recall", "F1", "accuracy", "flagged"])
    print("\n" + t.to_string(index=False, na_rep="-"))
    for s in ["valid", "test"]:
        print(f"{s}: LightGBM recall at the baseline's precision = "
              f"{m[s]['lightgbm_recall_at_baseline_precision']:.3f} "
              f"(baseline recall {m[s]['baseline_last_result']['recall']:.3f})")


def plot_pr(y, preds, metrics, thr, p_gb) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    colors = [BLUE, ORANGE, AQUA]
    for ax, s in zip(axes, ["valid", "test"]):
        for (name, p), c in zip(preds.items(), colors):
            prec, rec, _ = precision_recall_curve(y[s], p[s])
            ax.plot(rec, prec, color=c, lw=2,
                    label=f"{name} (PR-AUC {average_precision_score(y[s], p[s]):.2f})")
        b = metrics[s]["baseline_last_result"]
        ax.plot(b["recall"], b["precision"], "o", color=INK, ms=8, mec="white", mew=1.5,
                label="Repeat last result")
        lg = metrics[s]["lightgbm"]
        ax.plot(lg["recall"], lg["precision"], "D", color=BLUE, ms=8, mec="white", mew=1.5,
                label=f"LightGBM at threshold {thr:.2f}")
        ax.axhline(y[s].mean(), color=INK_2, lw=0.8, ls="--")
        ax.text(0.99, y[s].mean() + 0.015, "random guess", ha="right", fontsize=8, color=INK_2)
        ax.set_title({"valid": "Validation (2022–23)", "test": "Test (2024–26)"}[s])
        ax.set_xlabel("Recall (share of exceedances caught)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[0].set_ylabel("Precision (share of alerts that are real)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Precision–recall: model vs. baselines", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "11_pr_curves.png")
    plt.close(fig)


def plot_calibration(y, p) -> None:
    frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls="--")
    ax.text(0.62, 0.55, "perfect calibration", rotation=45, fontsize=8, color=INK_2)
    ax.plot(mean_pred, frac, "o-", color=BLUE, lw=2, ms=6)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed exceedance rate")
    ax.set_title("Calibration on test (2024–26)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(config.FIGURES / "12_calibration.png")
    plt.close(fig)


def plot_importance(model) -> pd.Series:
    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURE_COLS)
    share = (gain / gain.sum()).sort_values()
    top = share.tail(15)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top.index, top.values, color=BLUE, height=0.65)
    for yv, v in enumerate(top.values):
        ax.text(v + 0.003, yv, f"{v:.1%}", va="center", fontsize=8.5)
    ax.set_title("LightGBM feature importance (share of total gain)")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    fig.savefig(config.FIGURES / "13_feature_importance.png")
    plt.close(fig)
    return share.sort_values(ascending=False)


if __name__ == "__main__":
    main()
