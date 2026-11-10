"""Netflix Prize CSV feedback, following the MovieLens/Cornac loader API."""

from pathlib import Path

from ..data import Dataset, Reader
from ..utils.download import cached_file


_FILES = {"small": "data_small", "original": "data"}
_BASE_URL = "https://static.preferred.ai/cornac/datasets/netflix"


def load_feedback(
    fmt="UIR", variant="small", reader=None, *, path=None, cache_dir=None, timeout=60
):
    """Return user-item-rating tuples parsed by the existing ``Reader``.

    ``path`` selects a local comma-separated UIR/UIRT file, optionally with a
    Reader-compatible header. Convert Kaggle's ``combined_data_*.txt`` blocks
    to CSV first; see ``recsys/docs/add-dataset.md``. UIRT requires an integer
    timestamp, not an ISO date string.

    Without ``path``, download the Cornac-prepared ``small`` or ``original``
    archive and cache its CSV. Default to ``small`` for this extension example
    (Cornac defaults to ``original``). Both Reader and the return value hold
    the selected file in memory; use a local sample for lightweight trials.

    ``cache_dir`` defaults to the repository's ``data`` directory. Network,
    archive, file and Reader errors propagate to the caller.
    """
    if not isinstance(fmt, str) or fmt.upper() not in {"UIR", "UIRT"}:
        raise ValueError("fmt must be 'UIR' or 'UIRT'")
    fmt = fmt.upper()
    if not isinstance(variant, str) or variant.lower() not in _FILES:
        raise ValueError("variant must be 'small' or 'original'")
    variant = variant.lower()

    if path is None:
        filename = _FILES[variant]
        # cached_file names archives after the destination's parent directory.
        # Separate directories prevent small/original (and MovieLens) collisions.
        path = cached_file(
            f"{_BASE_URL}/{filename}.zip",
            Path(f"netflix_{variant}") / f"{filename}.csv",
            archive_member=f"netflix/{filename}.csv",
            cache_dir=cache_dir,
            timeout=timeout,
        )
    active_reader = Reader() if reader is None else reader
    return active_reader.read(path, fmt=fmt, sep=",")


class NetflixPrizeDataset(Dataset):
    """Optional Dataset subclass illustrating reuse of ``Dataset.build``."""

    @classmethod
    def from_feedback(cls, fmt="UIR", *, seed=None, **load_options):
        """Load feedback through Reader, then build ID maps and sparse data."""
        rows = load_feedback(fmt=fmt, **load_options)
        return cls.build(rows, fmt=fmt, seed=seed)
