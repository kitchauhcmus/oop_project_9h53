from pathlib import Path

import pytest

from recsys.datasets import movielens


class RecordingReader:
    def __init__(self, result=None):
        self.result = [] if result is None else result
        self.calls = []

    def read(self, path, **kwargs):
        self.calls.append((Path(path), kwargs))
        return self.result


@pytest.mark.parametrize("variant", ["small", "100k", "1m", "10M", "20m"])
def test_supported_variants_are_case_insensitive(variant):
    key, source = movielens._source(variant)
    assert key == variant.upper()
    assert source.ratings_path
    assert source.url.startswith("https://")
    assert source.movies_url is None or source.movies_url.startswith("https://")


def test_unknown_variant_lists_supported_values():
    with pytest.raises(ValueError, match="Unsupported.*SMALL.*100K"):
        movielens._source("unknown")


def test_load_feedback_from_local_path_uses_supplied_reader(tmp_path):
    path = tmp_path / "ratings.data"
    path.write_text("unused", encoding="utf-8")
    reader = RecordingReader([("u", "i", 5.0)])
    result = movielens.load_feedback(path=path, fmt="UIRT", reader=reader)
    assert result == [("u", "i", 5.0)]
    assert reader.calls == [(path, {"fmt": "UIRT"})]


def test_load_feedback_uses_variant_separator_and_header_skip(monkeypatch, tmp_path):
    ratings = tmp_path / "ratings.csv"
    ratings.write_text("unused", encoding="utf-8")
    monkeypatch.setattr(movielens, "_get_source_file", lambda *args, **kwargs: ratings)
    reader = RecordingReader([("u", "i", 5.0)])

    result = movielens.load_feedback(variant="small", reader=reader, cache_dir=tmp_path, timeout=3)
    assert result == [("u", "i", 5.0)]
    assert reader.calls == [(ratings, {"fmt": "UIR", "sep": ",", "skip_lines": 1})]


def test_get_source_file_builds_archive_member_and_movie_url(monkeypatch, tmp_path):
    calls = []

    def fake_cached_file(url, relative_path, **kwargs):
        calls.append((url, Path(relative_path), kwargs))
        return tmp_path / Path(relative_path)

    monkeypatch.setattr(movielens, "cached_file", fake_cached_file)
    _, small = movielens._source("small")
    movielens._get_source_file("SMALL", small, small.movies_path, cache_dir=tmp_path, timeout=4)
    assert calls[-1] == (
        small.url,
        Path("movielens/SMALL/movies.csv"),
        {"archive_member": "ml-latest-small/movies.csv", "cache_dir": tmp_path, "timeout": 4},
    )

    _, ml100k = movielens._source("100k")
    movielens._get_source_file("100K", ml100k, ml100k.movies_path)
    assert calls[-1][0] == ml100k.movies_url
    assert calls[-1][2]["archive_member"] is None


def test_load_movies_from_local_csv(tmp_path):
    path = tmp_path / "movies.csv"
    path.write_text('movieId,title,genres\n1,"Toy Story (1995)",Adventure|Animation\n', encoding="utf-8")
    assert movielens.load_movies(path) == [
        {"movieId": "1", "title": "Toy Story (1995)", "genres": "Adventure|Animation"}
    ]


def test_load_movies_for_csv_variant(monkeypatch, tmp_path):
    path = tmp_path / "movies.csv"
    path.write_text("movieId,title,genres\n1,Toy Story,Animation\n", encoding="utf-8")
    monkeypatch.setattr(movielens, "_get_source_file", lambda *args, **kwargs: path)
    assert movielens.load_movies(variant="small") == [
        {"movieId": "1", "title": "Toy Story", "genres": "Animation"}
    ]


def test_load_movies_for_100k_pipe_delimited_metadata(monkeypatch, tmp_path):
    path = tmp_path / "u.item"
    fields = ["1", "Toy Story (1995)", "01-Jan-1995", "", "url", "0", "1"]
    path.write_text("|".join(fields) + "\n", encoding="latin-1")
    monkeypatch.setattr(movielens, "_get_source_file", lambda *args, **kwargs: path)
    assert movielens.load_movies(variant="100K") == [
        {"movie_id": "1", "title": "Toy Story (1995)", "genres": ["0", "1"]}
    ]


def test_malformed_movie_metadata_is_rejected(monkeypatch, tmp_path):
    path = tmp_path / "u.item"
    path.write_text("malformed\n", encoding="latin-1")
    monkeypatch.setattr(movielens, "_get_source_file", lambda *args, **kwargs: path)
    with pytest.raises(ValueError, match="Malformed.*:1"):
        movielens.load_movies(variant="100K")

