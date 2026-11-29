import io
import ssl
from pathlib import Path
from urllib.error import URLError
from zipfile import ZipFile

import pytest

from recsys.data import cache as compatibility_cache
from recsys.utils import download


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_get_cache_dir_honors_explicit_directory(tmp_path):
    assert download.get_cache_dir(tmp_path) == tmp_path
    assert download.get_cache_dir() == download.REPO_ROOT / "data"


def test_download_streams_to_destination(monkeypatch, tmp_path):
    calls = []

    def fake_urlopen(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(b"payload")

    monkeypatch.setattr(download, "urlopen", fake_urlopen)
    destination = tmp_path / "nested" / "file.bin"
    download._download("https://example.test/file", destination, timeout=9)
    assert destination.read_bytes() == b"payload"
    assert not destination.with_name("file.bin.part").exists()
    assert calls[0][0].full_url == "https://example.test/file"
    assert calls[0][0].get_header("User-agent") == "Mozilla/5.0"
    assert calls[0][1]["timeout"] == 9
    context = calls[0][1]["context"]
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_download_removes_partial_file_after_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(download, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(URLError("offline")))
    destination = tmp_path / "file.bin"
    with pytest.raises(URLError):
        download._download("https://example.test/file", destination, timeout=1)
    assert not destination.exists()
    assert not destination.with_name("file.bin.part").exists()


def test_cached_file_reuses_existing_nonempty_file(monkeypatch, tmp_path):
    destination = tmp_path / "folder" / "file.txt"
    destination.parent.mkdir()
    destination.write_text("cached", encoding="utf-8")
    monkeypatch.setattr(download, "_download", lambda *args: pytest.fail("download should not run"))
    assert download.cached_file("unused", "folder/file.txt", cache_dir=tmp_path) == destination


def test_cached_file_downloads_plain_file(monkeypatch, tmp_path):
    def fake_download(url, destination, timeout):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"new")

    monkeypatch.setattr(download, "_download", fake_download)
    path = download.cached_file("https://example.test/file", "folder/file.txt", cache_dir=tmp_path)
    assert path == tmp_path / "folder/file.txt"
    assert path.read_bytes() == b"new"


def test_cached_file_extracts_archive_member(tmp_path):
    archive = tmp_path / "archives" / "SMALL.zip"
    archive.parent.mkdir()
    with ZipFile(archive, "w") as zip_file:
        zip_file.writestr("ml-small/ratings.csv", "user,item,rating\nu,i,5\n")

    path = download.cached_file(
        "unused", "movielens/SMALL/ratings.csv",
        archive_member="ml-small/ratings.csv", cache_dir=tmp_path,
    )
    assert path.read_text(encoding="utf-8") == "user,item,rating\nu,i,5\n"


def test_cached_file_rejects_parent_traversal(tmp_path):
    with pytest.raises(ValueError, match="cache directory"):
        download.cached_file("unused", "../secret", cache_dir=tmp_path)


def test_cached_file_rejects_absolute_destination(tmp_path):
    with pytest.raises(ValueError, match="cache directory"):
        download.cached_file("unused", tmp_path / "absolute", cache_dir=tmp_path)


@pytest.mark.parametrize("member", ["../secret", "/absolute/member"])
def test_cached_file_rejects_unsafe_archive_member(member, tmp_path):
    with pytest.raises(ValueError, match="inside the archive"):
        download.cached_file("unused", "safe/file", archive_member=member, cache_dir=tmp_path)


def test_cache_wrapper_and_compatibility_exports(monkeypatch, tmp_path):
    assert compatibility_cache.cache is download.cache
    assert compatibility_cache.cached_file is download.cached_file
    assert compatibility_cache.get_cache_dir is download.get_cache_dir
    calls = []

    def fake_cached_file(url, relative_path, **kwargs):
        calls.append((url, relative_path, kwargs))
        return tmp_path / relative_path

    monkeypatch.setattr(download, "cached_file", fake_cached_file)
    result = download.cache("https://example.test/data.zip", unzip=True, cache_dir=tmp_path, timeout=5)
    assert result == tmp_path / "data.zip"
    assert calls == [(
        "https://example.test/data.zip", "data.zip",
        {"archive_member": "data.zip", "cache_dir": tmp_path, "timeout": 5},
    )]

