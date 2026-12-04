"""Run the final training and serving entry functions on temporary offline inputs."""

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from scripts.pipeline_fixture import fixture_paths, write_inputs
from src import config
from src.features import build_features
from src.ingest import build_results_table
from src.labels import build_station_day
from src.train import main as train


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="beach-smoke-") as work:
        with fixture_paths(Path(work)):
            write_inputs(7_200, station_count=6, cell_count=3, beach_size=2)
            build_results_table()
            build_station_day()
            features = build_features()
            assert features.set_index(["station_id", "sample_date"]).index.is_unique
            assert set(features["split"]) == {"train", "valid", "test"}
            train()
            assert config.MODEL_PATH.is_file() and config.METRICS_PATH.is_file()
            with TestClient(app) as client:
                assert client.get("/health").json()["stations"] == 6
                response = client.get(
                    "/predict",
                    params={
                        "beach": "Fixture Beach 001",
                        "date": "2024-03-01",
                    },
                )
                response.raise_for_status()
                assert len(response.json()) == 2
                assert all(0 <= row["probability"] <= 1 for row in response.json())
    print("Offline smoke passed: CSV → labels → features → training → API.")


if __name__ == "__main__":
    main()
