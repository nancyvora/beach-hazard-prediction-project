# California Beach Hazard Prediction

[![CI](https://github.com/nancyvora/beach-hazard-prediction-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nancyvora/beach-hazard-prediction-project/actions/workflows/ci.yml)

Beach water-quality lab tests take **24–48 hours**. By the time a beach is posted for high
bacteria, people may already have been swimming in contaminated water, and the result
describes yesterday's water, not today's.

This project predicts, **before the lab result is back**, whether a California beach
monitoring station is likely to exceed state bacteria standards (AB 411) on a given day.
Predictions are served by a FastAPI service with an interactive map.

![Exceedance rate vs. rain](reports/figures/05_rain_vs_exceed.png)

---

## Results at a glance

Held-out evaluation on **2024 – Mar 2026** covered 53,910 station-days, of which
13.4% exceeded a standard. After this evaluation, the serving artifact is refit
on all available years. The table describes the held-out evaluation model.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Always predict "safe" | – | 0.50 | – | 0% | – | 86.6% |
| Baseline: repeat last known result | – | – | 46.2% | 43.2% | 0.45 | 85.7% |
| Baseline: station's historical rate | 0.416 | 0.804 | – | – | – | – |
| Logistic regression | 0.597 | 0.877 | 53.8% | 59.8% | 0.57 | 87.8% |
| **LightGBM** | **0.635** | **0.882** | **56.7%** | **60.2%** | **0.58** | **88.5%** |

- The decision threshold (0.285) maximizes F1 on the 2022–23 validation years.
- **At the baseline's precision, LightGBM catches 72% of exceedances vs. 43%**:
  about two-thirds more contaminated days for the same false-alarm rate.
- Predicted probabilities are well calibrated
  ([calibration plot](reports/figures/12_calibration.png)).
- Precision and recall trade off. The same model gives 88% precision at 20% recall,
  or 73% recall at 46% precision (see [Threshold](#choosing-the-threshold)).

**Why the scores can't be much higher:** when the *same* water was tested twice and at
least one result exceeded the limit, the two results disagreed **84%** of the time
(typically by 5×). Many exceedances also happen at stations with clean recent results
in dry weather, with no warning signs in the available data.

---

## Data

| Source | What | Used for |
|---|---|---|
| [CA Water Board: Beach Water Quality Monitoring Results (Bacteria)](https://data.ca.gov/@california-state-water-resources-control-board/beach-water-quality-postings-and-closures/r/7bd961cf-abe4-433b-8033-378161237ff3) | 2.3M lab results, 934 stations, 1.75 GB CSV | labels, station history |
| [Open-Meteo historical archive](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) | daily rain on a 0.25° grid, 63 cells | rain features (training) |
| [Open-Meteo forecast API](https://open-meteo.com/en/docs) | recent + 3-day forecast rain | rain features (live predictions) |

**Cleaning** ([src/ingest.py](src/ingest.py)): 2,317,268 rows → 2,114,009 kept (91%).
Dropped pre-2000 rows (statewide AB 411 monitoring began in 1999), qPCR `Copies/100ml`
results, unusable qualifiers, QC samples and duplicates. `<` results are treated as
below detection, so they never count as exceedances.

**Label** ([src/labels.py](src/labels.py)): one row per station per sample day
(713,242 rows). `exceed = 1` if any AB 411 single-sample standard is broken:

| Bacteria | Exceeds when |
|---|---|
| Total coliform | > 10,000 per 100 mL, or > 1,000 when fecal/total ratio > 0.1 |
| Fecal coliform / E. coli | > 400 per 100 mL |
| Enterococcus | > 104 per 100 mL |

Overall exceedance rate: **11.7%**.

---

## Key EDA findings

Full analysis: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). Figures are in [reports/figures/](reports/figures/).

| Finding | Evidence |
|---|---|
| Rain is the strongest outside driver | Exceedance rate 9% on dry days → **48%** after > 25 mm in the prior 3 days |
| Strong persistence | 42% chance of exceeding after an exceedance vs. 8% otherwise (5.4×) |
| Stations differ enormously | Median station 7%. Tijuana River and Orange County creek mouths (Doheny, Crystal Cove, Newport Bay) 85–99% |
| Winter is worse, even without rain | Dec–Feb ~19% vs. Jun–Sep ~8%; with no rain in the prior week, Nov–Mar is still 11% vs. 8% |
| Enterococcus drives exceedances | Involved in 79% of exceedance days |
| Recent years are harder | 2023 = 15% (very wet winter); test years ≈ 13% vs. 11.5% in training |

---

## Method

### Leakage-safe features ([src/features.py](src/features.py))

The model predicts day **D** using only what is known on the morning of D:

- **Station history** (16 features): uses only samples taken on or before **D − 2 days**,
  because lab results take 24–48 h. Includes the last known result per bacteria type,
  exceedance rate over the last 5 samples, long-run station rate (smoothed), average and
  maximum Enterococcus over the last 3 samples, how often the station fails after rain,
  and days since the last exceedance.
- **Rain** (6): rain on D−1, over the previous 3/7/30 days, wettest day in the previous 3,
  and days since the last rain. Rain on day D itself is never used.
- **Calendar** (4), **sampling** (1) and **location** (6, including county and water body type).

Leakage rules are enforced by unit tests ([tests/test_features.py](tests/test_features.py)).

### Training and evaluation ([src/train.py](src/train.py))

- **Time-based split:** train 2000–2021 · validate 2022–23 · test 2024–Mar 2026.
- Models: two baselines → logistic regression → LightGBM (early stopping on validation PR-AUC).
- The model, settings and threshold are all chosen on validation. The test years are scored once.
- The deployed model is refit on all years with the chosen settings.

### What drives predictions

![Feature importance](reports/figures/13_feature_importance.png)

Recent station history (exceedances in the last 5 samples, 28% of gain; long-run rate, 14%)
and yesterday's rain (9%) dominate, followed by recent Enterococcus levels.

### Improvement experiments ([src/experiments.py](src/experiments.py))

Candidate features were evaluated with **rolling time-based cross-validation**
(2018–19, 2020–21 and 2022–23 windows):

| Idea | Change in CV PR-AUC | Kept? |
|---|---:|---|
| Richer station history (Enterococcus mean/max of last 3, failure rate after rain) | +0.002, better in all 3 windows | ✅ |
| Tuned LightGBM settings | +0.003 | Retraining picked the earlier settings, which tied on 2022–23 |
| Neighbors (same beach, county last 7 days) | +0.000 | ❌ |
| Rain since last result, 14-day rain, dry spell before rain | −0.001 | ❌ |
| Station identity as a feature | −0.002 | ❌ (overfits) |
| Weighting recent years more | −0.001 | ❌ |

Net effect on test: PR-AUC 0.631 → **0.635**. Full logs are in
`reports/experiments_features.csv` and `reports/experiments_cv.csv`.

### Choosing the threshold

Set in [src/config.py](src/config.py) (`THRESHOLD_RULE`), then rerun `python -m src.train`:

| Rule | Threshold | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|
| `max_f1` (**current**: balanced) | 0.285 | 57% | 60% | 88.5% |
| `target_recall` with `TARGET_RECALL = 0.70` (catch more bad days) | 0.17 | 46% | 73% | ~85% |

---

## Web app and API

```bash
python -m uvicorn api.main:app --reload
```

Open **http://127.0.0.1:8000/** for the app, or **/docs** for the interactive API docs.

- **Map** of all 568 active stations colored by risk (Low < 11.5% · Moderate · High ≥ 28.5%).
  Hover for details, click to open a station.
- **Date controls:** any day from 2000 to 2 days ahead (future days use the rain forecast).
- **Search** by beach name. **Filter** by risk level.
- **Station panel:** probability and risk meter, the top factors behind the prediction
  (SHAP contributions), a 2-week rain chart with forecast, recent lab samples, and data warnings.
- Shareable links, e.g. `/?station=295&date=2024-02-06` (Santa Monica during the Feb 2024 storm: 86%, High).

| Endpoint | Description |
|---|---|
| `GET /health` | status, data dates, test metrics, risk bands |
| `GET /beaches?q=&county=&active_only=` | search stations |
| `GET /beaches/{station_id}` | one station |
| `GET /predict/{station_id}?date=` | prediction + explanation + context |
| `GET /predict?beach=huntington&date=` | all active stations at a beach, highest risk first |
| `GET /map?date=` | risk for every active station (batch, cached) |
| `GET /stations/{id}/rain?date=` | daily rain around a date |
| `GET /stations/{id}/samples?date=` | recent lab samples |

If the forecast service is down, the app falls back to Open-Meteo's archive server
(recent observed rain only). If both are down, it still answers, with a warning that
recent rain is missing.

---

## Setup and reproducing

Use Python **3.13.12** (the version in [`.python-version`](.python-version)).
LightGBM requires OpenMP. On macOS, install `libomp` (`brew install libomp`).
On Linux, install the distribution's OpenMP runtime (`libgomp1` on Ubuntu if needed).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.ingest      # download 1.75 GB CSV (resumable) + clean  -> results.parquet
python -m src.labels      # station-day table + exceedance label     -> station_day.parquet
python -m src.weather     # rain per grid cell (~10 min, rate limited) -> rainfall.parquet
python -m src.features    # 33 leakage-safe features                 -> features.parquet
python -m src.train       # train, evaluate, save model + figures    -> models/, reports/
python -m uvicorn api.main:app --port 8000
```

Optional: `python -m src.experiments` (round 1) and `python -m src.experiments round2`
(cross-validation + tuning, ~20 min).

### Tests and scaling checks

The GitHub Actions workflow runs lint, tests, pipeline smoke, and a tracked-file
guard on pushes and pull requests. Tests and smoke use temporary fixtures and a
small model trained during the run. Live weather failure paths use mocks.

```bash
python -m pip install -r requirements-ci.txt -r requirements-lint.txt
python -m pip check
ruff check .
ruff format --check scripts tests
python -m pytest -q --cov=src --cov=api
python -m scripts.smoke_pipeline
python scripts/check_repo_files.py
```

Run the offline scaling benchmark with `python -m scripts.benchmark_pipeline run`.
The [two-page M3 report](reports/DSC200_M3_Final_Report.pdf),
[verification table](reports/m3_acceptance.md), [test log](reports/m3_tests.txt),
and [raw benchmark measurements](reports/m3_benchmarks.json) are in `reports/`.

## Project layout

```
data/raw/            downloaded CSV (not committed)
data/processed/      results, station_day, stations, features (parquet)
data/external/       rainfall per grid cell
notebooks/01_eda.ipynb
src/config.py        paths, AB 411 thresholds, split dates, threshold rule
src/ingest.py        download + clean
src/labels.py        station-day table + label
src/weather.py       rainfall archive + live forecast
src/features.py      leakage-safe features
src/train.py         training, evaluation, plots
src/experiments.py   feature / tuning experiments
src/predict.py       serving: batch + single predictions, explanations
api/main.py          FastAPI app
api/static/          web app (HTML/CSS/JS, Leaflet map)
models/              model.joblib (+ earlier versions)
reports/             metrics.json, experiment logs, figures/
tests/               pytest suite
```

---

## Limitations

- **Lab data ends 2026-03-05.** For current dates, station history is about 9 months old.
  Predictions then lean on rain, season and the station's long-run behavior, and the app
  shows a warning. Rerun the pipeline when data.ca.gov updates.
- **353 of 921 stations are discontinued** (not sampled within the last year of data).
  They are hidden by default and flagged when viewed.
- **Measurement noise** limits any model: repeat samples of the same water often disagree.
- **Rain resolution:** a 0.25° (~25 km) grid can miss very local storms.
- **Missing drivers:** tides, waves, stream flow, sewage spills and same-day field
  observations aren't in the model. USGS stream-flow data for creek-mouth beaches is the
  most promising next step.
- **Not an official advisory.** Always follow posted beach warnings.
