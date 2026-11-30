"""Read MovieLens-style, delimited, basket, and session user-item interactions."""

import ast
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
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


def ubi_parser(tokens):
    """Parse a sequence of ``(user, basket, item)`` tokens."""
    if len(tokens) < 3:
        raise ValueError("UBI interaction requires at least 3 fields")
    user = _require_id(tokens[0], "user")
    basket = _require_id(tokens[1], "basket")
    item = _require_id(tokens[2], "item")
    return (user, basket, item)


def ubit_parser(tokens):
    """Parse a sequence of ``(user, basket, item, timestamp)`` tokens."""
    if len(tokens) < 4:
        raise ValueError("UBIT interaction requires at least 4 fields")
    user, basket, item = ubi_parser(tokens[:3])
    timestamp = int(str(tokens[3]).strip())
    return (user, basket, item, timestamp)


def ubitjson_parser(tokens):
    """Parse a sequence of ``(user, basket, item, timestamp, json)`` tokens."""
    if len(tokens) < 5:
        raise ValueError("UBITJson interaction requires at least 5 fields")
    user, basket, item, timestamp = ubit_parser(tokens[:4])
    extra_data = _parse_json_payload(tokens[4])
    return (user, basket, item, timestamp, extra_data)


def usit_parser(tokens):
    """Parse a sequence of ``(user, session, item, timestamp)`` tokens."""
    if len(tokens) < 4:
        raise ValueError("USIT interaction requires at least 4 fields")
    user = _require_id(tokens[0], "user")
    session = _require_id(tokens[1], "session")
    item = _require_id(tokens[2], "item")
    timestamp = int(str(tokens[3]).strip())
    return (user, session, item, timestamp)


def usitjson_parser(tokens):
    """Parse a sequence of ``(user, session, item, timestamp, json)`` tokens."""
    if len(tokens) < 5:
        raise ValueError("USITJson interaction requires at least 5 fields")
    user, session, item, timestamp = usit_parser(tokens[:4])
    extra_data = _parse_json_payload(tokens[4])
    return (user, session, item, timestamp, extra_data)


def sit_parser(tokens):
    """Parse a sequence of ``(session, item, timestamp)`` tokens."""
    if len(tokens) < 3:
        raise ValueError("SIT interaction requires at least 3 fields")
    session = _require_id(tokens[0], "session")
    item = _require_id(tokens[1], "item")
    timestamp = int(str(tokens[2]).strip())
    return (session, item, timestamp)


def sitjson_parser(tokens):
    """Parse a sequence of ``(session, item, timestamp, json)`` tokens."""
    if len(tokens) < 4:
        raise ValueError("SITJson interaction requires at least 4 fields")
    session, item, timestamp = sit_parser(tokens[:3])
    extra_data = _parse_json_payload(tokens[3])
    return (session, item, timestamp, extra_data)


def _iter_non_empty_rows(file, sep, skip_lines):
    """Stream non-empty parsed rows with exact 1-based physical line numbers."""
    stream = itertools.islice(file, skip_lines, None)
    if len(sep) == 1:
        csv_reader = csv.reader(stream, delimiter=sep)
        for row in csv_reader:
            if row and any(cell.strip() for cell in row):
                yield skip_lines + csv_reader.line_num, row
    else:
        for line_number, line in enumerate(stream, start=skip_lines + 1):
            row = line.rstrip("\r\n").split(sep)
            if row and any(cell.strip() for cell in row):
                yield line_number, row


class Reader:
    """Read interaction files as rating, basket, or session tuples.

    Supports ``UIR``, ``UIRT``, ``UBI``, ``UBIT``, ``UBITJson``, ``USIT``,
    ``USITJson``, ``SIT``, and ``SITJson`` formats in both named-column CSV/TSV
    files and headerless delimited files.

    Optional Cornac-style frequency and basket filtering parameters default to
    no-op values so ``Reader()`` preserves full backward compatibility.
    """

    _COLUMN_ALIASES = {
        "U": ("userid", "user_id", "user"),
        "B": ("basketid", "basket_id", "basket"),
        "S": ("sessionid", "session_id", "session"),
        "I": ("movieid", "itemid", "movie_id", "item_id", "item"),
        "R": ("rating", "score"),
        "T": ("timestamp", "time"),
        "J": ("json", "extra", "extra_data", "metadata"),
    }
    _FORMAT_KEYS = {
        "UIR": ("U", "I", "R"),
        "UIRT": ("U", "I", "R", "T"),
        "UBI": ("U", "B", "I"),
        "UBIT": ("U", "B", "I", "T"),
        "UBITJSON": ("U", "B", "I", "T", "J"),
        "USIT": ("U", "S", "I", "T"),
        "USITJSON": ("U", "S", "I", "T", "J"),
        "SIT": ("S", "I", "T"),
        "SITJSON": ("S", "I", "T", "J"),
    }
    _ROW_PARSERS = {
        "UBI": ubi_parser,
        "UBIT": ubit_parser,
        "UBITJSON": ubitjson_parser,
        "USIT": usit_parser,
        "USITJSON": usitjson_parser,
        "SIT": sit_parser,
        "SITJSON": sitjson_parser,
    }
    _BASKET_FORMATS = {"UBI", "UBIT", "UBITJSON"}
    _RATING_FORMATS = {"UIR", "UIRT"}
    _MISSING_IDS = _MISSING_IDS

    def __init__(
        self,
        min_user_freq=1,
        min_item_freq=1,
        min_basket_size=1,
        max_basket_size=None,
        min_basket_sequence=1,
    ):
        if min_user_freq < 1:
            raise ValueError("min_user_freq must be at least 1")
        if min_item_freq < 1:
            raise ValueError("min_item_freq must be at least 1")
        if min_basket_size < 1:
            raise ValueError("min_basket_size must be at least 1")
        if max_basket_size is not None and max_basket_size < min_basket_size:
            raise ValueError("max_basket_size must be greater than or equal to min_basket_size")
        if min_basket_sequence < 1:
            raise ValueError("min_basket_sequence must be at least 1")
        self.min_user_freq = int(min_user_freq)
        self.min_item_freq = int(min_item_freq)
        self.min_basket_size = int(min_basket_size)
        self.max_basket_size = None if max_basket_size is None else int(max_basket_size)
        self.min_basket_sequence = int(min_basket_sequence)

    def _filter_uir(self, rows):
        if self.min_user_freq <= 1 and self.min_item_freq <= 1:
            return rows
        current = rows
        while current:
            prev_len = len(current)
            if self.min_item_freq > 1:
                item_counts = Counter(row[1] for row in current)
                current = [row for row in current if item_counts[row[1]] >= self.min_item_freq]
            if self.min_user_freq > 1:
                user_counts = Counter(row[0] for row in current)
                current = [row for row in current if user_counts[row[0]] >= self.min_user_freq]
            if len(current) == prev_len:
                break
        return current

    def _filter_basket(self, rows):
        if (
            self.min_user_freq <= 1
            and self.min_item_freq <= 1
            and self.min_basket_size <= 1
            and self.max_basket_size is None
            and self.min_basket_sequence <= 1
        ):
            return rows
        current = rows
        while current:
            prev_len = len(current)
            if self.min_item_freq > 1:
                item_counts = Counter(row[2] for row in current)
                current = [row for row in current if item_counts[row[2]] >= self.min_item_freq]
            if self.min_user_freq > 1:
                user_counts = Counter(row[0] for row in current)
                current = [row for row in current if user_counts[row[0]] >= self.min_user_freq]
            if self.min_basket_size > 1 or self.max_basket_size is not None:
                basket_sizes = Counter((row[0], row[1]) for row in current)
                current = [
                    row for row in current
                    if basket_sizes[(row[0], row[1])] >= self.min_basket_size
                    and (
                        self.max_basket_size is None
                        or basket_sizes[(row[0], row[1])] <= self.max_basket_size
                    )
                ]
            if self.min_basket_sequence > 1:
                user_baskets = defaultdict(set)
                for row in current:
                    user_baskets[row[0]].add(row[1])
                current = [
                    row for row in current
                    if len(user_baskets[row[0]]) >= self.min_basket_sequence
                ]
            if len(current) == prev_len:
                break
        return current

    def read(self, file_path, fmt="UIR", sep="\t", skip_lines=0, encoding="utf-8"):
        valid_formats = (
            "'UIR', 'UIRT', 'UBI', 'UBIT', 'UBITJson', "
            "'USIT', 'USITJson', 'SIT', or 'SITJson'"
        )
        if not isinstance(fmt, str):
            raise ValueError(f"fmt must be one of {valid_formats}")
        fmt_key = fmt.upper()
        if fmt_key not in self._FORMAT_KEYS:
            raise ValueError(f"fmt must be one of {valid_formats}")
        if not isinstance(sep, str) or not sep:
            raise ValueError("sep must be a non-empty string")
        if skip_lines < 0:
            raise ValueError("skip_lines must be non-negative")

        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Ratings file not found: {path}")

        keys = self._FORMAT_KEYS[fmt_key]
        row_parser = self._ROW_PARSERS.get(fmt_key)
        result = []

        with path.open("r", encoding=encoding, newline="") as file:
            row_iter = _iter_non_empty_rows(file, sep=sep, skip_lines=skip_lines)
            first_entry = next(row_iter, None)
            if first_entry is None:
                return []

            first_line_number, first_row = first_entry
            first_normalized = [cell.strip().lower() for cell in first_row]
            has_header = all(
                any(value in self._COLUMN_ALIASES[key] for value in first_normalized)
                for key in keys
            )
            if has_header:
                indexes = {
                    key: next(
                        i for i, value in enumerate(first_normalized)
                        if value in self._COLUMN_ALIASES[key]
                    )
                    for key in keys
                }
                data_iter = row_iter
            else:
                indexes = {key: index for index, key in enumerate(keys)}
                data_iter = itertools.chain([(first_line_number, first_row)], row_iter)

            merge_trailing_json = (
                "J" in indexes
                and indexes["J"] == len(keys) - 1
                and (not has_header or len(first_row) == len(keys))
            )

            for line_number, row in data_iter:
                try:
                    if row_parser is not None:
                        if merge_trailing_json and len(row) > len(keys):
                            tokens = [row[indexes[key]] for key in keys[:-1]]
                            tokens.append(sep.join(row[indexes["J"]:]))
                        else:
                            tokens = [row[indexes[key]] for key in keys]
                        values = row_parser(tokens)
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

        if fmt_key in self._BASKET_FORMATS:
            return self._filter_basket(result)
        if fmt_key in self._RATING_FORMATS:
            return self._filter_uir(result)
        return result


class RatingReader(Reader):
    """Compatibility wrapper for the earlier ``RatingReader(path)`` API."""

    def __init__(self, file_path=None, **read_options):
        super().__init__()
        self.file_path = file_path
        self.read_options = read_options

    def get_data(self, file_path=None):
        path = file_path or self.file_path
        if path is None:
            raise ValueError("Provide file_path when constructing or calling get_data().")
        return self.read(path, fmt="UIRT", **self.read_options)
