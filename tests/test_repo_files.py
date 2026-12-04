from pathlib import Path

import pytest

from scripts.check_repo_files import violations


@pytest.mark.parametrize(
    ("path", "size", "allowed"),
    [
        ("data/raw/results.csv", 300, False),
        ("data/.gitkeep", 0, True),
        ("models/model.joblib", 300, False),
        ("tests/fixtures/small.parquet", 300, True),
        ("src/leaked.parquet", 300, False),
        ("reports/experiments_cv.csv", 300, True),
        ("reports/export.csv", 300, False),
        ("docs/huge.png", 6_000_000, False),
    ],
)
def test_data_guard_policy(path, size, allowed):
    assert (not violations(Path(path), size)) is allowed
