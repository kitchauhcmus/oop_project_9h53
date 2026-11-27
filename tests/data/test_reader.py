import csv
from pathlib import Path

import pytest

from recsys.data import RatingReader, Reader, ubit_parser, ubitjson_parser
from recsys.exceptions import DataFormatError


INVALID_CASES = [
    "na_rating",
    "missing_user",
    "missing_item",
    "na_user",
    "na_item",
    "na_timestamp",
    "nan_rating",
    "positive_infinity",
    "negative_infinity",
]


def _write_fixture_row(path, row):
    columns = ["userId", "movieId", "rating", "timestamp"]
    with path.open("w", encoding="utf-8", newline="") as file:
        output = csv.DictWriter(file, fieldnames=columns)
        output.writeheader()
        output.writerow({column: row[column] for column in columns})


def test_reads_named_columns_in_any_order(tmp_path):
    path = tmp_path / "ratings.csv"
    path.write_text(
        "timestamp,score,item_id,user_id\n100,4.5,m1,u1\n101,3,m2,u2\n",
        encoding="utf-8",
    )
    assert Reader().read(path, fmt="UIRT", sep=",") == [
        ("u1", "m1", 4.5, 100),
        ("u2", "m2", 3.0, 101),
    ]


def test_reads_headerless_single_and_multi_character_separators(tmp_path):
    tab_path = tmp_path / "ratings.tsv"
    tab_path.write_text("u1\ti1\t5\t10\n\nu2\ti2\t4\t20\n", encoding="utf-8")
    assert Reader().read(tab_path, fmt="UIRT") == [
        ("u1", "i1", 5.0, 10), ("u2", "i2", 4.0, 20),
    ]

    dat_path = tmp_path / "ratings.dat"
    dat_path.write_text("u1::i1::5::10\n", encoding="utf-8")
    assert Reader().read(dat_path, fmt="UIRT", sep="::") == [("u1", "i1", 5.0, 10)]


def test_skip_lines_and_empty_file(tmp_path):
    path = tmp_path / "ratings.txt"
    path.write_text("ignored\nu1,i1,5\n", encoding="utf-8")
    assert Reader().read(path, sep=",", skip_lines=1) == [("u1", "i1", 5.0)]
    path.write_text("\n\n", encoding="utf-8")
    assert Reader().read(path, sep=",") == []


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"fmt": "UI"}, "fmt"),
        ({"sep": ""}, "sep"),
        ({"sep": None}, "sep"),
        ({"skip_lines": -1}, "skip_lines"),
    ],
)
def test_invalid_reader_options(tmp_path, kwargs, message):
    path = tmp_path / "ratings.txt"
    path.write_text("u\ti\t5\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        Reader().read(path, **kwargs)


def test_missing_and_malformed_files_report_context(tmp_path):
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        Reader().read(missing)

    malformed = tmp_path / "bad.csv"
    malformed.write_text("user,item,rating\nu,i,invalid\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match=r"bad\.csv:2"):
        Reader().read(malformed, sep=",")


def test_valid_row_from_invalid_data_fixture(invalid_interaction_rows, tmp_path):
    path = tmp_path / "valid.csv"
    _write_fixture_row(path, invalid_interaction_rows["valid"])
    assert Reader().read(path, fmt="UIRT", sep=",") == [("u1", "m1", 5.0, 100)]


@pytest.mark.parametrize("case", INVALID_CASES)
def test_invalid_fixture_rows_are_rejected(case, invalid_interaction_rows, tmp_path):
    path = tmp_path / f"{case}.csv"
    _write_fixture_row(path, invalid_interaction_rows[case])
    with pytest.raises(DataFormatError, match=rf"{case}\.csv:2"):
        Reader().read(path, fmt="UIRT", sep=",")


def test_combined_invalid_fixture_reports_first_bad_row():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "invalid_ratings.csv"
    with pytest.raises(DataFormatError, match=r"invalid_ratings\.csv:3"):
        Reader().read(path, fmt="UIRT", sep=",")


def test_rating_reader_compatibility_api(tmp_path):
    path = tmp_path / "ratings.tsv"
    path.write_text("u\ti\t5\t123\n", encoding="utf-8")
    assert RatingReader(path).get_data() == [("u", "i", 5.0, 123)]
    assert RatingReader(sep="\t").get_data(path) == [("u", "i", 5.0, 123)]
    with pytest.raises(ValueError, match="file_path"):
        RatingReader().get_data()


def test_ubit_and_ubitjson_parsers_direct():
    assert ubit_parser(["u1", "b1", "i1", "100"]) == ("u1", "b1", "i1", 100)
    assert ubitjson_parser(["u1", "b1", "i1", "100", '{"price": 50, "qty": 2}']) == (
        "u1", "b1", "i1", 100, {"price": 50, "qty": 2},
    )
    assert ubitjson_parser(["u1", "b1", "i1", "100", "{'price': 50}"]) == (
        "u1", "b1", "i1", 100, {"price": 50},
    )
    assert ubitjson_parser(["u1", "b1", "i1", "100", "[1, 2]"]) == (
        "u1", "b1", "i1", 100, [1, 2],
    )
    with pytest.raises(ValueError, match="4 fields"):
        ubit_parser(["u1", "b1", "i1"])
    with pytest.raises(ValueError, match="5 fields"):
        ubitjson_parser(["u1", "b1", "i1", "100"])


@pytest.mark.parametrize("fmt", ["UBIT", "ubit"])
def test_reads_ubit_headerless_and_named_columns(tmp_path, fmt):
    tsv_path = tmp_path / "baskets.tsv"
    tsv_path.write_text("u1\tb1\ti1\t100\n\nu2\tb2\ti2\t200\n", encoding="utf-8")
    assert Reader().read(tsv_path, fmt=fmt, sep="\t") == [
        ("u1", "b1", "i1", 100),
        ("u2", "b2", "i2", 200),
    ]

    header_path = tmp_path / "baskets_header.tsv"
    header_path.write_text(
        "timestamp\titem_id\tbasket_id\tuser_id\n100\ti1\tb1\tu1\n",
        encoding="utf-8",
    )
    assert Reader().read(header_path, fmt=fmt, sep="\t") == [("u1", "b1", "i1", 100)]


@pytest.mark.parametrize("fmt", ["UBITJson", "ubitjson"])
def test_reads_ubitjson_headerless_and_named_columns(tmp_path, fmt):
    tsv_path = tmp_path / "baskets_json.tsv"
    tsv_path.write_text(
        'u1\tb1\ti1\t100\t{"qty": 1, "price": 25}\n'
        "u2\tb2\ti2\t200\t{'qty': 3, 'price': 10}\n",
        encoding="utf-8",
    )
    assert Reader().read(tsv_path, fmt=fmt, sep="\t") == [
        ("u1", "b1", "i1", 100, {"qty": 1, "price": 25}),
        ("u2", "b2", "i2", 200, {"qty": 3, "price": 10}),
    ]

    header_path = tmp_path / "baskets_json_header.tsv"
    header_path.write_text(
        "timestamp\tmetadata\titem\tbasket\tuser\n"
        '100\t{"cat": "grocery"}\ti1\tb1\tu1\n',
        encoding="utf-8",
    )
    assert Reader().read(header_path, fmt=fmt, sep="\t") == [
        ("u1", "b1", "i1", 100, {"cat": "grocery"}),
    ]


@pytest.mark.parametrize(
    "row, fmt",
    [
        ("u1\tb1\ti1", "UBIT"),
        ("\tb1\ti1\t100", "UBIT"),
        ("u1\tN/A\ti1\t100", "UBIT"),
        ("u1\tb1\tnull\t100", "UBIT"),
        ("u1\tb1\ti1\tbad_ts", "UBIT"),
        ("u1\tb1\ti1\t100", "UBITJson"),
        ("u1\tb1\ti1\t100\t", "UBITJson"),
        ("u1\tb1\ti1\t100\t{broken", "UBITJson"),
        ("u1\tb1\ti1\t100\t12345", "UBITJson"),
    ],
)
def test_invalid_ubit_and_ubitjson_rows_raise_data_format_error(tmp_path, row, fmt):
    path = tmp_path / "bad_basket.tsv"
    path.write_text(row + "\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match=r"bad_basket\.tsv:1"):
        Reader().read(path, fmt=fmt, sep="\t")


