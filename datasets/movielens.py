"""Helpers for the MovieLens ml-latest-small data bundled with this project."""

from pathlib import Path

from data.reader import Reader


DATA_DIR = Path(__file__).resolve().parent / "data"


def load_feedback(fmt="UIR", path=None, reader=None):
    """Load local MovieLens ratings as interaction tuples.

    Args:
        fmt: ``UIR`` for user/item/rating or ``UIRT`` to include timestamp.
        path: Optional path to another MovieLens-compatible ratings CSV.
        reader: Optional :class:`data.reader.Reader` instance.
    """
    ratings_path = Path(path) if path is not None else DATA_DIR / "ratings.csv"
    return (reader or Reader()).read(ratings_path, fmt=fmt)


def load_movies(path=None):
    """Return movie metadata rows as dictionaries."""
    import csv

    movies_path = Path(path) if path is not None else DATA_DIR / "movies.csv"
    if not movies_path.is_file():
        raise FileNotFoundError(f"Movie metadata file not found: {movies_path}")
    with movies_path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))
