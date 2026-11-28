"""Ta Feng Grocery basket dataset loader, following the Cornac loader API.

Built around the Ta Feng Grocery Dataset (transactions from November 2000 to
February 2001), using the repository's shared ``Reader`` and external cache.
"""

from pathlib import Path

from ..data import Reader
from ..utils.download import cached_file

_URL = "https://static.preferred.ai/cornac/datasets/tafeng/basket.zip"
_RELATIVE_PATH = Path("tafeng") / "basket.txt"
_ARCHIVE_MEMBER = "tafeng/basket.txt"
_VALID_FORMATS = {"UBIT", "UBITJSON"}


def load_basket(
    fmt="UBITJson", reader=None, *, path=None, cache_dir=None, timeout=60
):
    """Load Ta Feng basket transactions as ``UBIT`` or ``UBITJson`` tuples.

    Args:
        fmt: ``UBIT`` ``(user, basket, item, timestamp)`` or ``UBITJson``
            ``(user, basket, item, timestamp, extra_data)``.
        reader: Optional compatible reader; defaults to ``recsys.data.Reader``.
        path: Optional local tab-separated basket file. When omitted, downloads
            and caches the Cornac-prepared archive on first use.
        cache_dir: Optional cache root directory. Defaults to ``REPO_ROOT/data``.
        timeout: Download timeout in seconds.

    Returns:
        A list of parsed transaction tuples with string IDs.
    """
    if not isinstance(fmt, str) or fmt.upper() not in _VALID_FORMATS:
        raise ValueError("fmt must be 'UBIT' or 'UBITJson'")

    if path is None:
        path = cached_file(
            _URL,
            _RELATIVE_PATH,
            archive_member=_ARCHIVE_MEMBER,
            cache_dir=cache_dir,
            timeout=timeout,
        )

    active_reader = Reader() if reader is None else reader
    return active_reader.read(path, fmt=fmt, sep="\t")
