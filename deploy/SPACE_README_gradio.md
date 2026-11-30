---
title: Beach Hazard Prediction
emoji: 🌊
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: Predict CA beach bacteria risk before lab results
---

# California Beach Bacteria Risk

Beach water-quality lab tests take 24–48 hours, so warnings describe yesterday's water.
This app predicts the chance that a sample at a California beach monitoring station
would exceed state bacteria standards (AB 411) on a given day, **before** the lab result
is back.

- **Map** of 568 active stations colored by predicted risk. Click a station for details.
- **Station panel:** probability, the main factors behind it, a 2-week rain chart with
  forecast, and recent lab samples.
- **API docs** at [`/docs`](./docs).

**Model:** LightGBM on 26 years of CA Water Board monitoring data plus Open-Meteo rainfall.
On 2024–26 test data: PR-AUC 0.635, ROC-AUC 0.88, precision 57%, recall 60%, accuracy 88.5%.

**Data:** [CA State Water Resources Control Board: Beach Water Quality Monitoring Results](https://data.ca.gov/dataset/beach-water-quality-postings-and-closures),
rain from [Open-Meteo](https://open-meteo.com/) (ERA5 archive + forecast).

Lab data in this app runs through 2026-03-05, so station history for current dates is
older than ideal.

*Not an official advisory. Always follow posted beach warnings.*
