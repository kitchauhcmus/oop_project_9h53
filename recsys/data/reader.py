"""Read MovieLens-style, delimited, and basket-based user-item interactions."""

import ast
import csv
import json
import math
from io import StringIO
from pathlib import Path
from ..exceptions import DataFormatError

_MISSING_IDS = {"", "n/a", "na", "null", "none"}


def _require_id(value, label):
    text = str(value).strip()
    if text.lower() in _MISSING_IDS:
        raise ValueError(f"{label} ID is missing")
    return text


def _parse_json_payload(value):
    text = str(value).strip()
    if not text:
        raise ValueError("JSON metadata is missing")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError) as error:
            raise ValueError("invalid JSON metadata") from error
    if not isinstance(parsed, (dict, list)):
        raise ValueError("JSON metadata must be an object or array")
    return parsed


def ubit_parser(tokens):
    """Parse a sequence of ``(user, basket, item, timestamp)`` tokens."""
    if len(tokens) < 4:
        raise ValueError("UBIT interaction requires at least 4 fields")
    user = _require_id(tokens[0], "user")
    basket = _require_id(tokens[1], "basket")
    item = _require_id(tokens[2], "item")
    timestamp = int(str(tokens[3]).strip())
    return (user, basket, item, timestamp)


def ubitjson_parser(tokens):
    """Parse a sequence of ``(user, basket, item, timestamp, json)`` tokens."""
    if len(tokens) < 5:
        raise ValueError("UBITJson interaction requires at least 5 fields")
    user, basket, item, timestamp = ubit_parser(tokens[:4])
    extra_data = _parse_json_payload(tokens[4])
    return (user, basket, item, timestamp, extra_data)


class Reader:
    """Read interaction files as ``UIR``, ``UIRT``, ``UBIT``, or ``UBITJson`` tuples.

    Supports named-column CSV files (including MovieLens ``ratings.csv``),
    headerless delimited files such as MovieLens 100K's tab-separated ``u.data``,
    and basket transaction files such as Ta Feng's ``basket.txt``.
    The ``sep`` and ``skip_lines`` arguments match the commonly used Cornac
    ``Reader.read`` call shape.
    """

    _COLUMN_ALIASES = {
        "U": ("userid", "user_id", "user"),
        "B": ("basketid", "basket_id", "basket"),
        "I": ("movieid", "itemid", "movie_id", "item_id", "item"),
        "R": ("rating", "score"),
        "T": ("timestamp", "time"),
        "J": ("json", "extra", "extra_data", "metadata"),
    }
    _FORMAT_KEYS = {
        "UIR": ("U", "I", "R"),
        "UIRT": ("U", "I", "R", "T"),
        "UBIT": ("U", "B", "I", "T"),
        "UBITJSON": ("U", "B", "I", "T", "J"),
    }
    _MISSING_IDS = _MISSING_IDS

    def read(self, file_path, fmt="UIR", sep="\t", skip_lines=0, encoding="utf-8"):
        if not isinstance(fmt, str):
            raise ValueError("fmt must be one of 'UIR', 'UIRT', 'UBIT', or 'UBITJson'")
        fmt_key = fmt.upper()
        if fmt_key not in self._FORMAT_KEYS:
            raise ValueError("fmt must be one of 'UIR', 'UIRT', 'UBIT', or 'UBITJson'")
        if not isinstance(sep, str) or not sep:
            raise ValueError("sep must be a non-empty string")
        if skip_lines < 0:
            raise ValueError("skip_lines must be non-negative")

        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Ratings file not found: {path}")

        with path.open("r", encoding=encoding, newline="") as file:
            lines = file.readlines()[skip_lines:]
        if len(sep) == 1:
            rows = list(csv.reader(StringIO("".join(lines)), delimiter=sep))
        else:
            rows = [line.rstrip("\r\n").split(sep) for line in lines]
        rows = [row for row in rows if row and any(cell.strip() for cell in row)]
        if not rows:
            return []

        keys = self._FORMAT_KEYS[fmt_key]
        first = [cell.strip().lower() for cell in rows[0]]
        has_header = all(
            any(value in self._COLUMN_ALIASES[key] for value in first)
            for key in keys
        )
        if has_header:
            indexes = {
                key: next(i for i, value in enumerate(first) if value in self._COLUMN_ALIASES[key])
                for key in keys
            }
            data_rows = rows[1:]
            first_data_line = skip_lines + 2
        else:
            indexes = {key: index for index, key in enumerate(keys)}
            data_rows = rows
            first_data_line = skip_lines + 1

        result = []
        for line_number, row in enumerate(data_rows, start=first_data_line):
            try:
                if fmt_key == "UBIT":
                    tokens = [row[indexes[key]] for key in keys]
                    values = ubit_parser(tokens)
                elif fmt_key == "UBITJSON":
                    tokens = [row[indexes[key]] for key in keys]
                    values = ubitjson_parser(tokens)
                else:
                    user = _require_id(row[indexes["U"]], "user")
                    item = _require_id(row[indexes["I"]], "item")
                    rating = float(row[indexes["R"]].strip())
                    if not math.isfinite(rating):
                        raise ValueError("rating must be finite")
                    values = (user, item, rating)
                    if "T" in indexes:
                        values += (int(row[indexes["T"]].strip()),)
                result.append(values)
            except (IndexError, TypeError, ValueError) as error:
                raise DataFormatError(
                    f"Invalid interaction at {path}:{line_number}: {error}"
                ) from error
        return result


class RatingReader(Reader):
    """Compatibility wrapper for the earlier ``RatingReader(path)`` API."""

    def __init__(self, file_path=None, **read_options):
        self.file_path = file_path
        self.read_options = read_options

    def get_data(self, file_path=None):
        path = file_path or self.file_path
        if path is None:
            raise ValueError("Provide file_path when constructing or calling get_data().")
        return self.read(path, fmt="UIRT", **self.read_options)
