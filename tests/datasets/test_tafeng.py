from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest

from recsys.datasets import tafeng
from recsys.exceptions import DataFormatError


@pytest.fixture
def basket_file(tmp_path):
    path = tmp_path / "basket.txt"
    path.write_text(
        'u1\tb1\ti1\t973036800\t{"qty": 1, "price": 50}\n'
        "u2\tb2\ti2\t973123200\t{'qty': 2, 'price': 30}\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("fmt", ["UBIT", "ubit", "UBITJson", "ubitjson"])
def test_local_basket_file_ubit_and_ubitjson(basket_file, fmt):
    rows = tafeng.load_basket(fmt=fmt, path=basket_file)
    expected = [
        ("u1", "b1", "i1", 973036800, {"qty": 1, "price": 50}),
        ("u2", "b2", "i2", 973123200, {"qty": 2, "price": 30}),
    ]
    if fmt.upper() == "UBIT":
        assert rows == [row[:4] for row in expected]
    else:
        assert rows == expected


def test_local_basket_with_named_header(tmp_path):
    path = tmp_path / "basket_header.tsv"
    path.write_text(
        "timestamp\textra_data\titem_id\tbasket_id\tuser_id\n"
        '973036800\t{"qty": 4}\ti1\tb1\tu1\n',
        encoding="utf-8",
    )
    assert tafeng.load_basket(fmt="UBITJson", path=path) == [
        ("u1", "b1", "i1", 973036800, {"qty": 4})
    ]


def test_supplied_reader_is_used_without_download(tmp_path, monkeypatch):
    download = Mock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(tafeng, "cached_file", download)
    reader = Mock()
    reader.read.return_value = [("u1", "b1", "i1", 973036800, {"qty": 1})]
    path = tmp_path / "local_basket.txt"
    assert tafeng.load_basket(path=path, reader=reader) == reader.read.return_value
    reader.read.assert_called_once_with(path, fmt="UBITJson", sep="\t")
    download.assert_not_called()


@pytest.mark.parametrize("fmt", ["UIR", "UIRT", "CSV", None, []])
def test_invalid_fmt_fails_before_io(monkeypatch, fmt):
    download = Mock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(tafeng, "cached_file", download)
    with pytest.raises(ValueError, match="fmt"):
        tafeng.load_basket(fmt=fmt)
    download.assert_not_called()


def test_download_and_reader_delegation(basket_file, tmp_path, monkeypatch):
    download = Mock(return_value=basket_file)
    monkeypatch.setattr(tafeng, "cached_file", download)
    rows = tafeng.load_basket(fmt="UBIT", cache_dir=tmp_path, timeout=7)
    assert rows[0] == ("u1", "b1", "i1", 973036800)
    download.assert_called_once_with(
        "https://static.preferred.ai/cornac/datasets/tafeng/basket.zip",
        Path("tafeng/basket.txt"),
        archive_member="tafeng/basket.txt",
        cache_dir=tmp_path,
        timeout=7,
    )


def test_archived_download_is_cached(tmp_path, monkeypatch):
    from recsys.utils import download

    urls = []

    def fake_download(url, destination, timeout):
        urls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "w") as archive:
            archive.writestr(
                "tafeng/basket.txt",
                'u1\tb1\ti1\t973036800\t{"price": 50}\n',
            )

    monkeypatch.setattr(download, "_download", fake_download)
    first = tafeng.load_basket(cache_dir=tmp_path)
    second = tafeng.load_basket(cache_dir=tmp_path)
    assert first == [("u1", "b1", "i1", 973036800, {"price": 50})]
    assert second == first
    assert len(urls) == 1
    assert (tmp_path / "archives/tafeng.zip").exists()
    assert (tmp_path / "tafeng/basket.txt").exists()


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timeout"),
        HTTPError("url", 403, "Forbidden", {}, None),
        HTTPError("url", 404, "Not Found", {}, None),
    ],
)
def test_network_errors_propagate(monkeypatch, error):
    monkeypatch.setattr(tafeng, "cached_file", Mock(side_effect=error))
    with pytest.raises(type(error)):
        tafeng.load_basket()


@pytest.mark.parametrize(
    "row, fmt",
    [
        ("\tb1\ti1\t100", "UBIT"),
        ("u1\tN/A\ti1\t100", "UBIT"),
        ("u1\tb1\ti1", "UBIT"),
        ("u1\tb1\ti1\t2000-11-01", "UBIT"),
        ("u1\tb1\ti1\t100", "UBITJson"),
        ("u1\tb1\ti1\t100\t{bad", "UBITJson"),
        ("u1\tb1\ti1\t100\t42", "UBITJson"),
    ],
)
def test_invalid_or_missing_data_uses_reader_error(tmp_path, row, fmt):
    path = tmp_path / "bad.txt"
    path.write_text(row + "\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match=r"bad\.txt:1"):
        tafeng.load_basket(fmt=fmt, path=path)


@pytest.mark.parametrize(
    "content",
    ["", "\n \n", "user_id\tbasket_id\titem_id\ttimestamp\tjson\n"],
)
def test_empty_basket_file_returns_empty_list(tmp_path, content):
    path = tmp_path / "empty.txt"
    path.write_text(content, encoding="utf-8")
    assert tafeng.load_basket(path=path) == []


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        tafeng.load_basket(path=tmp_path / "missing.txt")
