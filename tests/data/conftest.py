import csv
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def invalid_interaction_rows():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "invalid_ratings.csv"
    with path.open(encoding="utf-8", newline="") as file:
        return {row["case"]: row for row in csv.DictReader(file)}

