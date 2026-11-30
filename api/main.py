"""FastAPI service for California beach bacteria-risk predictions.

Run:   uvicorn api.main:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from datetime import date as Date
from pathlib import Path
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import Predictor, StationNotFound

STATIC_DIR = Path(__file__).parent / "static"


# --------------------------------------------------------------------------- schemas
class Station(BaseModel):
    station_id: int
    beach_name: str | None
    station_name: str
    county: str
    lat: float | None
    lon: float | None
    first_sample: Date
    last_sample: Date
    n_samples: int
    active: bool = Field(description="Sampled within a year of the dataset's latest date")


class Factor(BaseModel):
    feature: str
    description: str
    value: float | str | None
    effect: Literal["raises risk", "lowers risk"]
    contribution: float = Field(description="SHAP contribution in log-odds")


class Context(BaseModel):
    last_known_result_date: Date | None
    last_known_result_exceeded: bool | None
    exceedances_in_last_5_samples: float | None
    station_long_run_exceed_rate: float | None
    rain_yesterday_mm: float | None
    rain_prev_3_days_mm: float | None
    days_since_rain: int | None
    rain_source: str


class Prediction(BaseModel):
    station: Station
    date: Date
    probability: float = Field(description="Probability a sample exceeds AB 411 standards")
    risk_level: Literal["Low", "Moderate", "High"]
    exceed_predicted: bool
    threshold: float
    context: Context
    top_factors: list[Factor]
    warnings: list[str]


class MapStation(BaseModel):
    station_id: int
    beach_name: str | None
    station_name: str
    county: str
    lat: float | None
    lon: float | None
    probability: float
    risk_level: Literal["Low", "Moderate", "High"]
    rain_prev_3_days_mm: float | None


class RiskMap(BaseModel):
    date: Date
    data_through: Date
    rain_source: str
    warning: str | None = None
    counts: dict[str, int]
    stations: list[MapStation]


class RainDay(BaseModel):
    date: Date
    precip_mm: float | None
    forecast: bool


class RainWindow(BaseModel):
    date: Date
    source: str
    days: list[RainDay]


class Sample(BaseModel):
    date: Date
    exceeded: bool
    known: bool = Field(description="Whether the lab result would be back by the requested date")
    enterococcus: float | None
    total_coliform: float | None
    fecal_coliform: float | None
    e_coli: float | None


class RecentSamples(BaseModel):
    date: Date
    samples: list[Sample]


class Health(BaseModel):
    status: str
    stations: int
    active_stations: int
    data_through: Date
    model_trained_on: str
    model_test_metrics: dict
    risk_bands: dict[str, float] = Field(description="Low below low_below; High from high_from")


# --------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()  # load model + data once
    yield


app = FastAPI(
    title="California Beach Hazard Prediction",
    description=(
        "Predicts whether a California beach monitoring station is likely to exceed "
        "state bacteria standards (AB 411) on a given day, before lab results "
        "(24-48 h) are available. Data: CA State Water Resources Control Board; "
        "rain: Open-Meteo."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


def predictor(request: Request) -> Predictor:
    return request.app.state.predictor


def run_prediction(p: Predictor, station_id: int, date: Date | None) -> dict:
    return call(p.predict, station_id, date)


def call(fn, *args) -> dict:
    """Run a predictor method, mapping its errors to HTTP status codes."""
    try:
        return fn(*args)
    except StationNotFound:
        station_id = args[0] if args else "?"
        raise HTTPException(404, f"Station {station_id} not found")
    except ValueError as e:
        raise HTTPException(422, str(e))
    except requests.RequestException:
        raise HTTPException(503, "Weather service unavailable; try again or use a past date")


# --------------------------------------------------------------------------- routes
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def home():
    """Interactive web app."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/map", response_model=RiskMap, tags=["predictions"])
def risk_map(
    request: Request,
    date: Date | None = Query(None, description="YYYY-MM-DD; defaults to today"),
):
    """Risk for every active station on a date (used by the map)."""
    return call(predictor(request).predict_all, date)


@app.get("/stations/{station_id}/rain", response_model=RainWindow, tags=["beaches"])
def station_rain(request: Request, station_id: int, date: Date | None = None):
    """Daily rain for the 14 days before `date` and up to 2 days after (forecast when ahead)."""
    return call(predictor(request).rain_window, station_id, date)


@app.get("/stations/{station_id}/samples", response_model=RecentSamples, tags=["beaches"])
def station_samples(request: Request, station_id: int, date: Date | None = None,
                    n: int = Query(12, ge=1, le=100)):
    """The station's most recent lab samples before `date`."""
    return call(predictor(request).recent_samples, station_id, date, n)


@app.get("/health", response_model=Health, tags=["meta"])
def health(request: Request):
    p = predictor(request)
    return {
        "status": "ok",
        "stations": len(p.station_table),
        "active_stations": len(p.search(active_only=True, limit=10_000)),
        "data_through": p.data_end.date(),
        "model_trained_on": p.model_info["trained_on"],
        "model_test_metrics": p.model_info["test_metrics"],
        "risk_bands": p.bands,
    }


@app.get("/beaches", response_model=list[Station], tags=["beaches"])
def list_beaches(
    request: Request,
    q: str | None = Query(None, description="Search beach/station name, e.g. 'santa monica'"),
    county: str | None = Query(None, description="Exact county name, e.g. 'Orange'"),
    active_only: bool = Query(True, description="Only stations still being sampled"),
    limit: int = Query(50, ge=1, le=1000),
):
    """Search monitoring stations by beach or station name."""
    return predictor(request).search(q, county, active_only, limit)


@app.get("/beaches/{station_id}", response_model=Station, tags=["beaches"])
def get_station(request: Request, station_id: int):
    try:
        return predictor(request).station(station_id)
    except StationNotFound:
        raise HTTPException(404, f"Station {station_id} not found")


@app.get("/predict/{station_id}", response_model=Prediction, tags=["predictions"])
def predict(
    request: Request,
    station_id: int,
    date: Date | None = Query(None, description="YYYY-MM-DD; defaults to today"),
):
    """Predicted risk that a sample at this station exceeds bacteria standards on `date`."""
    return run_prediction(predictor(request), station_id, date)


@app.get("/predict", response_model=list[Prediction], tags=["predictions"])
def predict_beach(
    request: Request,
    beach: str = Query(..., min_length=2, description="Beach name search, e.g. 'huntington'"),
    date: Date | None = Query(None, description="YYYY-MM-DD; defaults to today"),
    limit: int = Query(10, ge=1, le=50),
):
    """Predict every active station matching a beach name, highest risk first."""
    p = predictor(request)
    stations = p.search(beach, active_only=True, limit=limit)
    if not stations:
        raise HTTPException(404, f"No active stations match '{beach}'")
    preds = [run_prediction(p, s["station_id"], date) for s in stations]
    return sorted(preds, key=lambda r: r["probability"], reverse=True)
