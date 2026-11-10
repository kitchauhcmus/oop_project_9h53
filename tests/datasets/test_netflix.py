from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from zipfile import ZipFile

import numpy as np
import pytest

from recsys.data import Dataset
from recsys.datasets import NetflixPrizeDataset, netflix
from recsys.eval_methods import BaseMethod, RatioSplit
from recsys.exceptions import DataFormatError
from recsys.experiment import Experiment
from recsys.metrics import Precision
from recsys.models import GlobalAvgRecommender


@pytest.fixture
def feedback(tmp_path):
    path = tmp_path / "ratings.csv"
    path.write_text("user_id,item_id,rating,timestamp\nu1,m1,5,1104537600\nu2,m2,4,1104624000\n",
                    encoding="utf-8")
    return path


@pytest.mark.parametrize("fmt", ["UIR", "uirt"])
def test_local_csv_and_optional_subclass(feedback, fmt):
    rows = netflix.load_feedback(fmt, path=feedback)
    expected = [("u1", "m1", 5.0, 1104537600), ("u2", "m2", 4.0, 1104624000)]
    assert rows == [row[:len(fmt)] for row in expected]
    data = NetflixPrizeDataset.from_feedback(fmt, path=feedback, seed=123)
    assert isinstance(data, Dataset)
    assert type(data) is NetflixPrizeDataset
    assert data.uid_map == {"u1": 0, "u2": 1}
    assert data.iid_map == {"m1": 0, "m2": 1}
    assert data.seed == 123
    np.testing.assert_array_equal(data.uir_tuple[2], [5.0, 4.0])
    assert data.csr_matrix.shape == (2, 2)
    if fmt.upper() == "UIRT":
        np.testing.assert_array_equal(data.timestamps, [1104537600, 1104624000])
    else:
        assert data.timestamps is None


def test_supplied_reader_is_used_without_download(tmp_path, monkeypatch):
    download = Mock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(netflix, "cached_file", download)
    reader = Mock()
    reader.read.return_value = [("u", "m", 4.0)]
    path = tmp_path / "local.csv"
    assert netflix.load_feedback(path=path, reader=reader) == reader.read.return_value
    reader.read.assert_called_once_with(path, fmt="UIR", sep=",")
    download.assert_not_called()


@pytest.mark.parametrize("options", [
    {"fmt": "CSV"}, {"fmt": None}, {"fmt": []},
    {"variant": "100K"}, {"variant": None}, {"variant": []},
])
def test_invalid_options_fail_before_io(monkeypatch, options):
    download = Mock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(netflix, "cached_file", download)
    with pytest.raises(ValueError):
        netflix.load_feedback(**options)
    download.assert_not_called()


@pytest.mark.parametrize("variant,filename", [("SMALL", "data_small"), ("original", "data")])
def test_download_and_reader_delegation(feedback, tmp_path, monkeypatch, variant, filename):
    download = Mock(return_value=feedback)
    monkeypatch.setattr(netflix, "cached_file", download)
    assert netflix.load_feedback(variant=variant, cache_dir=tmp_path, timeout=7)[0] == ("u1", "m1", 5.0)
    download.assert_called_once_with(
        f"https://static.preferred.ai/cornac/datasets/netflix/{filename}.zip",
        Path(f"netflix_{variant.lower()}/{filename}.csv"),
        archive_member=f"netflix/{filename}.csv", cache_dir=tmp_path, timeout=7,
    )


def test_archived_variants_have_separate_caches(tmp_path, monkeypatch):
    from recsys.utils import download

    urls = []

    def fake_download(url, destination, timeout):
        urls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        filename = url.rsplit("/", 1)[1].replace(".zip", ".csv")
        rating = 5 if "small" in filename else 3
        with ZipFile(destination, "w") as archive:
            archive.writestr(f"netflix/{filename}", f"u1,m1,{rating},1104537600\n")

    monkeypatch.setattr(download, "_download", fake_download)
    for variant, rating in [("small", 5.0), ("original", 3.0), ("small", 5.0)]:
        assert netflix.load_feedback(variant=variant, cache_dir=tmp_path) == [("u1", "m1", rating)]
    assert len(urls) == 2
    assert (tmp_path / "archives/netflix_small.zip").exists()
    assert (tmp_path / "archives/netflix_original.zip").exists()


@pytest.mark.parametrize("error", [TimeoutError("timeout"), HTTPError("url", 403, "Forbidden", {}, None)])
def test_network_errors_propagate(monkeypatch, error):
    monkeypatch.setattr(netflix, "cached_file", Mock(side_effect=error))
    with pytest.raises(type(error)):
        netflix.load_feedback()


@pytest.mark.parametrize("row,fmt", [
    (",m1,5", "UIR"), ("u1,N/A,5", "UIR"), ("u1,m1", "UIR"),
    ("u1,m1,NaN", "UIR"), ("u1,m1,Inf", "UIR"), ("u1,m1,bad", "UIR"),
    ("u1,m1,5", "UIRT"), ("u1,m1,5,2005-01-01", "UIRT"),
    ("1:\n123,5,2005-01-01", "UIR"),
])
def test_invalid_or_missing_data_uses_reader_error(tmp_path, row, fmt):
    path = tmp_path / "bad.csv"
    path.write_text(row + "\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match=r"bad\.csv:1"):
        netflix.load_feedback(fmt, path=path)


def test_timestamp_is_optional_in_uir(tmp_path):
    path = tmp_path / "ratings.csv"
    path.write_text("u1,m1,5\n", encoding="utf-8")
    assert netflix.load_feedback(path=path) == [("u1", "m1", 5.0)]


@pytest.mark.parametrize("content", ["", "\n \n", "user_id,item_id,rating\n"])
def test_empty_feedback_vs_build(tmp_path, content):
    path = tmp_path / "empty.csv"
    path.write_text(content, encoding="utf-8")
    assert netflix.load_feedback(path=path) == []
    with pytest.raises(ValueError, match="empty"):
        NetflixPrizeDataset.from_feedback(path=path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        netflix.load_feedback(path=tmp_path / "missing.csv")


def test_duplicate_policy(tmp_path):
    path = tmp_path / "duplicates.csv"
    path.write_text("u1,m1,5\nu1,m1,1\n", encoding="utf-8")
    assert len(netflix.load_feedback(path=path)) == 2
    with pytest.warns(UserWarning, match="duplicate"):
        data = NetflixPrizeDataset.from_feedback(path=path)
    assert data.uir_tuple[2].tolist() == [5.0]
    with pytest.raises(ValueError, match="Duplicate"):
        RatioSplit(netflix.load_feedback(path=path), test_size=1)


def test_model_pickle_and_experiment(feedback, tmp_path):
    data = NetflixPrizeDataset.from_feedback(path=feedback)
    model = GlobalAvgRecommender().fit(data)
    assert model.predict("u1", "m2") == 4.5
    data.save(tmp_path / "netflix.pkl")
    restored = NetflixPrizeDataset.load(tmp_path / "netflix.pkl")
    assert type(restored) is NetflixPrizeDataset
    assert restored.iid_map == data.iid_map
    method = BaseMethod.from_splits(
        netflix.load_feedback(path=feedback), [("u1", "m2", 5), ("u2", "m1", 5)],
        rating_threshold=4.0, exclude_unknowns=True,
    )
    result = Experiment(method, [model], [Precision(1), Precision(2)],
                        save_dir=tmp_path, show_validation=False).run()[0]
    assert result.metric_avg_results["Precision@1"] == 1.0
    assert result.metric_avg_results["Precision@2"] == 0.5
