import ssl
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import certifi


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def get_cache_dir(cache_dir=None):
    return REPO_ROOT / "data" if cache_dir is None else Path(cache_dir)


def _download(url, destination, timeout):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    # Use certifi because some Python installations (notably the project's
    # Windows/Python 3.14 environment) do not locate a usable system CA store.
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(request, timeout=timeout, context=ssl_context) as response, temporary.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        temporary.replace(destination)
    except (OSError, URLError):
        temporary.unlink(missing_ok=True)
        raise


def cached_file(url, relative_path, *, archive_member=None, cache_dir=None, timeout=60):
    """Download or extract one file into the external cache and return its path."""
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("relative_path must stay inside the cache directory")

    root = get_cache_dir(cache_dir)
    destination = root / relative
    if destination.is_file() and destination.stat().st_size:
        return destination

    if archive_member is None:
        _download(url, destination, timeout)
        return destination

    member_path = PurePosixPath(archive_member)
    if member_path.is_absolute() or ".." in member_path.parts:
        raise ValueError("archive_member must stay inside the archive")

    archive_path = root / "archives" / (relative.parent.name + ".zip")
    if not archive_path.is_file() or not archive_path.stat().st_size:
        _download(url, archive_path, timeout)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        with ZipFile(archive_path) as archive:
            with archive.open(member_path.as_posix()) as source, temporary.open("wb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        if not temporary.stat().st_size:
            raise OSError(f"Downloaded dataset member is empty: {archive_member}")
        temporary.replace(destination)
    except (BadZipFile, KeyError, OSError):
        temporary.unlink(missing_ok=True)
        raise
    return destination


def cache(url, unzip=False, relative_path=None, cache_dir=None, timeout=60):
    """Cornac-shaped cache helper for plain files and ZIP members."""
    if relative_path is None:
        relative_path = url.rsplit("/", 1)[-1]
    return cached_file(
        url,
        relative_path,
        archive_member=relative_path if unzip else None,
        cache_dir=cache_dir,
        timeout=timeout,
    )
