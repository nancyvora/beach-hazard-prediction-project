import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from api.main import app
from scripts.pipeline_fixture import fixture_paths, write_inputs
from src.features import build_features
from src.ingest import build_results_table
from src.labels import build_station_day
from src.predict import Predictor
from src.train import main as train


@pytest.fixture(autouse=True)
def deny_external_requests(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Use a fixture or mock for external HTTP")

    monkeypatch.setattr(requests.sessions.Session, "send", fail)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    """Build a real, small model and its Parquets once for serving tests."""
    with fixture_paths(tmp_path_factory.mktemp("pipeline")):
        write_inputs(7_200, station_count=6, cell_count=3, beach_size=2)
        build_results_table()
        build_station_day()
        features = build_features()
        train()
        yield features


@pytest.fixture
def predictor(pipeline):
    return Predictor()


@pytest.fixture
def client(pipeline):
    with TestClient(app) as local_client:
        yield local_client


@pytest.fixture
def query_date():
    return pd.Timestamp("2024-03-01")
