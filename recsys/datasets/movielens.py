"""MovieLens dataset loaders with first-use download and external caching."""

import csv
from dataclasses import dataclass
from pathlib import Path

try:  # Also supports placement under ``recsys.datasets`` in the team project.
    from ..data import Reader
    from ..utils.download import cached_file
except ImportError:
    from data import Reader
    from utils.download import cached_file


@dataclass(frozen=True)
class MovieLensSource:
    url: str
    ratings_path: str
    separator: str
    skip_lines: int = 0
    archive_member: str | None = None
    movies_path: str | None = None
    movies_url: str | None = None


_SOURCES = {
    "SMALL": MovieLensSource(
        "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "ratings.csv", ",", 1, "ml-latest-small/ratings.csv",
        "ml-latest-small/movies.csv",
    ),
    "100K": MovieLensSource(
        "http://files.grouplens.org/datasets/movielens/ml-100k/u.data",
        "u.data", "\t", movies_path="u.item",
        movies_url="http://files.grouplens.org/datasets/movielens/ml-100k/u.item",
    ),
    "1M": MovieLensSource(
        "http://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "ratings.dat", "::", 0, "ml-1m/ratings.dat", "ml-1m/movies.dat",
    ),
    "10M": MovieLensSource(
        "http://files.grouplens.org/datasets/movielens/ml-10m.zip",
        "ratings.dat", "::", 0, "ml-10M100K/ratings.dat", "ml-10M100K/movies.dat",
    ),
    "20M": MovieLensSource(
        "http://files.grouplens.org/datasets/movielens/ml-20m.zip",
        "ratings.csv", ",", 1, "ml-20m/ratings.csv", "ml-20m/movies.csv",
    ),
}


def _source(variant):
    key = str(variant).upper()
    try:
        return key, _SOURCES[key]
    except KeyError as error:
        raise ValueError(
            f"Unsupported MovieLens variant {variant!r}; choose one of "
            f"{', '.join(_SOURCES)}."
        ) from error


def _get_source_file(key, source, relative_name, *, cache_dir=None, timeout=60):
    archive_member = None
    url = source.url
    if source.archive_member:
        archive_member = str(Path(source.archive_member).parent / relative_name).replace("\\", "/")
    elif relative_name == source.movies_path and source.movies_url:
        url = source.movies_url
    return cached_file(
        url,
        Path("movielens") / key / relative_name,
        archive_member=archive_member,
        cache_dir=cache_dir,
        timeout=timeout,
    )


def load_feedback(
    fmt="UIR", variant="100K", reader=None, *, path=None, cache_dir=None, timeout=60
):
    """Load MovieLens interactions, downloading and caching them on first use.

    Args:
        fmt: ``UIR`` (user, item, rating) or ``UIRT`` (plus timestamp).
        path: Optional local interaction file. When omitted, fetch the selected
            MovieLens dataset on first use.
        variant: ``small``, ``100K``, ``1M``, ``10M`` or ``20M``.
        reader: Optional compatible reader; defaults to this project's Reader.
        cache_dir: Optional cache location. By default data is stored in
            ``~/.9h53`` or the directory set by ``NINEH53_DATA_HOME``.
        timeout: Download timeout in seconds.

    Returns:
        A list of interaction tuples, with IDs represented as strings.
    """
    active_reader = reader or Reader()
    if path is not None:
        return active_reader.read(path, fmt=fmt)

    key, source = _source(variant)
    ratings_file = _get_source_file(
        key, source, source.ratings_path, cache_dir=cache_dir, timeout=timeout
    )
    return active_reader.read(
        ratings_file,
        fmt=fmt,
        sep=source.separator,
        skip_lines=source.skip_lines,
    )


def load_movies(path=None, *, variant="100K", cache_dir=None, timeout=60):
    """Load MovieLens movie metadata as dictionaries."""
    if path is not None:
        with Path(path).open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    key, source = _source(variant)
    if source.movies_path is None:
        raise ValueError(f"Movie metadata is unavailable for variant {variant!r}.")

    metadata_file = _get_source_file(
        key, source, source.movies_path, cache_dir=cache_dir, timeout=timeout
    )
    if source.separator == ",":
        with metadata_file.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    rows = []
    with metadata_file.open("r", encoding="latin-1", newline="") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.rstrip("\r\n").split(source.separator)
            if key == "100K":
                if len(fields) < 3:
                    raise ValueError(f"Malformed movie row at {metadata_file}:{line_number}")
                rows.append({"movie_id": fields[0], "title": fields[1], "genres": fields[5:]})
            else:
                if len(fields) < 3:
                    raise ValueError(f"Malformed movie row at {metadata_file}:{line_number}")
                rows.append({"movie_id": fields[0], "title": fields[1], "genres": fields[2]})
    return rows

