"""Measure the final offline pipeline and FastAPI with isolated synthetic workloads."""

import argparse
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.pipeline_fixture import fixture_paths, write_inputs
from src import config

SIZES = (230_268, 1_000_000, 2_317_268)
STAGES = ("cleaning", "labels", "eda", "features", "training", "api")


def benchmark_api(requests_per_endpoint: int) -> dict:
    import numpy as np
    from fastapi.testclient import TestClient

    from api.main import app

    def measure(client, path, params, verify):
        response = client.get(path, params=params)
        response.raise_for_status()
        verify(response.json())
        samples = []
        for _ in range(requests_per_endpoint):
            start = time.perf_counter()
            response = client.get(path, params=params)
            samples.append(1000 * (time.perf_counter() - start))
            response.raise_for_status()
        return {
            "samples": len(samples),
            "median_ms": statistics.median(samples),
            "p95_ms": float(np.percentile(samples, 95)),
            "max_ms": max(samples),
            "samples_ms": samples,
        }

    def verify_health(body):
        assert body["status"] == "ok"

    start = time.perf_counter()
    with TestClient(app) as client:
        runtime = time.perf_counter() - start
        health = measure(client, "/health", {}, verify_health)
        predictions = {}
        for limit in (1, 10, 50):

            def verify(body):
                assert len(body) == limit
                assert all(0 <= row["probability"] <= 1 for row in body)
                assert all(
                    row["context"]["rain_source"] == "era5_archive" for row in body
                )

            predictions[str(limit)] = measure(
                client,
                "/predict",
                {"beach": "Fixture Beach 001", "date": "2024-03-01", "limit": limit},
                verify,
            )
    return {"startup_seconds": runtime, "health": health, "predictions": predictions}


def stage_result(
    stage: str, rows: int, stations: int, cells: int, requests: int
) -> dict:
    if stage == "prepare":
        write_inputs(rows, stations, cells, beach_size=50)
        return {"raw_bytes": config.RAW_CSV.stat().st_size}

    if stage == "cleaning":
        from src.ingest import build_results_table

        return {"output_rows": len(build_results_table())}
    if stage == "labels":
        from src.labels import build_station_day

        return {"output_rows": len(build_station_day())}
    if stage == "eda":
        notebook = json.loads((config.ROOT / "notebooks" / "01_eda.ipynb").read_text())
        figures_before = set(config.FIGURES.iterdir())
        scope = {}
        for index, cell in enumerate(notebook["cells"], 1):
            if cell["cell_type"] == "code":
                code = compile(
                    "".join(cell["source"]), f"01_eda.ipynb:cell{index}", "exec"
                )
                exec(code, scope)
        return {"figures": len(set(config.FIGURES.iterdir()) - figures_before)}
    if stage == "features":
        from src.features import build_features

        frame = build_features()
        return {
            "output_rows": len(frame),
            "splits": frame["split"].value_counts().to_dict(),
        }
    if stage == "training":
        from src.train import main

        main()
        return {"artifact_bytes": config.MODEL_PATH.stat().st_size}
    return benchmark_api(requests)


def run_stage(args) -> None:
    with fixture_paths(args.work):
        start = time.perf_counter()
        result = stage_result(
            args.stage, args.rows, args.stations, args.cells, args.requests
        )
        result["wall_seconds"] = time.perf_counter() - start
        # getrusage reports bytes on macOS and KiB on Linux.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
        args.result.write_text(json.dumps(result, indent=2) + "\n")


def run_benchmark(args) -> None:
    environment = {
        **os.environ,
        "TZ": "America/Los_Angeles",
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": str(args.threads),
        "LOKY_MAX_CPU_COUNT": str(args.threads),
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    results = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "system": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "thread_limits": {
            k: environment[k]
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "LOKY_MAX_CPU_COUNT",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "pandas",
                "numpy",
                "pyarrow",
                "scikit-learn",
                "lightgbm",
                "matplotlib",
                "fastapi",
                "httpx",
            )
        },
        "fixture_seed": 42,
        "workloads": [],
    }
    for rows in args.sizes:
        stations, cells = (711, 48) if rows <= 230_268 else (934, 63)
        workload = {
            "raw_rows": rows,
            "raw_columns": 93,
            "stations": stations,
            "rain_cells": cells,
            "stages": {},
        }
        results["workloads"].append(workload)
        with tempfile.TemporaryDirectory(prefix="beach-benchmark-") as temp:
            work = Path(temp)
            environment["MPLCONFIGDIR"] = str(work / "mpl-config")
            for stage in ("prepare", *STAGES):
                print(f"\n--- {rows:,} rows · {stage} ---", flush=True)
                result_file = work / f"{stage}.json"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.benchmark_pipeline",
                        "stage",
                        "--stage",
                        stage,
                        "--rows",
                        str(rows),
                        "--stations",
                        str(stations),
                        "--cells",
                        str(cells),
                        "--requests",
                        str(args.requests),
                        "--work",
                        str(work),
                        "--result",
                        str(result_file),
                    ],
                    check=True,
                    env=environment,
                )
                result = json.loads(result_file.read_text())
                workload["stages"][stage] = result
                print(
                    f"{result['wall_seconds']:.3f} s · {result['peak_rss_bytes'] / 1e6:.1f} MB peak RSS",
                    flush=True,
                )
                args.output.write_text(json.dumps(results, indent=2) + "\n")
    results["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run")
    run.add_argument("--output", type=Path, default=Path("reports/m3_benchmarks.json"))
    run.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    run.add_argument("--requests", type=int, default=30)
    run.add_argument("--threads", type=int, default=4)
    stage = modes.add_parser("stage")
    stage.add_argument("--stage", choices=("prepare", *STAGES), required=True)
    for option in ("rows", "stations", "cells", "requests"):
        stage.add_argument(f"--{option}", type=int, required=True)
    stage.add_argument("--work", type=Path, required=True)
    stage.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "stage":
        run_stage(args)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
