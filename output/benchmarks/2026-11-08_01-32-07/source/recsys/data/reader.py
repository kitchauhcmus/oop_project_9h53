"""Read MovieLens-style and delimited user-item interactions."""

import csv
import math
from io import StringIO
from pathlib import Path
from ..exceptions import DataFormatError

class Reader:
    """Read interaction files as ``(user, item, rating[, timestamp])`` tuples.

    Supports named-column CSV files (including MovieLens ``ratings.csv``) and
    headerless delimited files such as MovieLens 100K's tab-separated ``u.data``.
    The ``sep`` and ``skip_lines`` arguments match the commonly used Cornac
    ``Reader.read`` call shape.
    """

    _COLUMN_ALIASES = {
        "U": ("userid", "user_id", "user"),
        "I": ("movieid", "itemid", "movie_id", "item_id", "item"),
        "R": ("rating", "score"),
        "T": ("timestamp", "time"),
    }
    _MISSING_IDS = {"", "n/a", "na", "null", "none"}

    def read(self, file_path, fmt="UIR", sep="\t", skip_lines=0, encoding="utf-8"):
        fmt = fmt.upper()
        if fmt not in {"UIR", "UIRT"}:
            raise ValueError("fmt must be 'UIR' or 'UIRT'")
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

        first = [cell.strip().lower() for cell in rows[0]]
        has_header = all(
            any(value in self._COLUMN_ALIASES[key] for value in first)
            for key in fmt
        )
        if has_header:
            indexes = {
                key: next(i for i, value in enumerate(first) if value in self._COLUMN_ALIASES[key])
                for key in fmt
            }
            data_rows = rows[1:]
            first_data_line = skip_lines + 2
        else:
            indexes = {key: index for index, key in enumerate("UIRT"[:len(fmt)])}
            data_rows = rows
            first_data_line = skip_lines + 1

        result = []
        for line_number, row in enumerate(data_rows, start=first_data_line):
            try:
                user = row[indexes["U"]].strip()
                item = row[indexes["I"]].strip()
                if user.lower() in self._MISSING_IDS:
                    raise ValueError("user ID is missing")
                if item.lower() in self._MISSING_IDS:
                    raise ValueError("item ID is missing")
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
