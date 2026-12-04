"""Reject tracked datasets, model artifacts, and files larger than 5 MB."""

import subprocess
from pathlib import Path

MAX_BYTES = 5_000_000
DATA_SUFFIXES = {
    ".csv",
    ".parquet",
    ".pq",
    ".pkl",
    ".pickle",
    ".joblib",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".keras",
}
REPORT_TABLES = {
    Path("reports/experiments_cv.csv"),
    Path("reports/experiments_features.csv"),
}


def violations(path: Path, size: int) -> list[str]:
    reasons = []
    if size > MAX_BYTES:
        reasons.append(f"{size:,} bytes exceeds {MAX_BYTES:,}")
    if path.parts[0] in {"data", "models"} and path.name != ".gitkeep":
        reasons.append("tracked data or model artifact")
    if (
        path.suffix.lower() in DATA_SUFFIXES
        and path.parts[:2] != ("tests", "fixtures")
        and path not in REPORT_TABLES
    ):
        reasons.append("dataset or model file outside tests/fixtures")
    return reasons


def main() -> None:
    # Read sizes and paths from the index so the guard also works before a commit.
    listing = subprocess.check_output(["git", "ls-files", "-z"]).decode()
    paths = listing.rstrip("\0").split("\0") if listing else []
    failures = []
    for name in paths:
        size = int(subprocess.check_output(["git", "cat-file", "-s", f":{name}"]))
        reasons = violations(Path(name), size)
        if reasons:
            failures.append(f"{name} ({', '.join(reasons)})")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Repository file guard passed for {len(paths)} tracked files.")


if __name__ == "__main__":
    main()
