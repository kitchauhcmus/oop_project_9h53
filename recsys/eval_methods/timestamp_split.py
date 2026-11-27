from bisect import bisect_left
from math import isfinite
from numbers import Integral, Real
from operator import itemgetter

from .base_method import BaseMethod
from .ratio_split import RatioSplit, _check_unique_pairs


def _interaction_timestamp(row):
    try:
        value = row[3]
        timestamp = int(value)
        if (isinstance(value, bool) or not isinstance(value, (Real, str))
                or (not isinstance(value, str) and value != timestamp)):
            raise ValueError
    except (IndexError, TypeError, ValueError, OverflowError) as error:
        raise ValueError('Each timestamped interaction must have an integer timestamp') from error
    return timestamp


class TimestampSplit(BaseMethod):
    """Split UIRT rows chronologically using cutoffs or sizes.

    All rows at a cutoff timestamp belong to the later split. Requested sizes
    may therefore change when multiple rows have the same timestamp.
    """

    _allow_empty_eval = True

    def __init__(self, data, val_timestamp=None, test_timestamp=None,
                 test_size=None, val_size=None, fmt='UIRT', **kwargs):
        if fmt.upper() != 'UIRT':
            raise ValueError("TimestampSplit requires fmt='UIRT'")
        interactions = [] if data is None else list(data)
        if not interactions:
            raise ValueError('data must contain UIRT interactions')
        _check_unique_pairs(interactions)
        super().__init__(data=interactions, fmt='UIRT', **kwargs)
        ordered = sorted(((_interaction_timestamp(row), row) for row in interactions), key=itemgetter(0))
        timestamps, rows = zip(*ordered)

        if val_timestamp is not None or test_timestamp is not None:
            if val_size is not None or test_size is not None:
                raise ValueError('Use timestamp cutoffs or split sizes, not both')
            cutoffs = (test_timestamp,) if val_timestamp is None else (test_timestamp, val_timestamp)
            for cutoff in cutoffs:
                if (isinstance(cutoff, bool) or not isinstance(cutoff, Real)
                        or (not isinstance(cutoff, Integral) and not isfinite(cutoff))):
                    raise ValueError('Timestamp cutoffs must be finite numbers and test_timestamp is required')
            if val_timestamp is not None and val_timestamp >= test_timestamp:
                raise ValueError('val_timestamp must be smaller than test_timestamp')
        else:
            n_train, n_val, n_test = RatioSplit.validate_size(
                val_size, 0.2 if test_size is None else test_size, len(rows),
            )
            if not n_test:
                raise ValueError('test_size must produce at least one test interaction')
            test_timestamp = timestamps[n_train + n_val]
            if n_val:
                val_timestamp = timestamps[n_train]

        test_start = bisect_left(timestamps, test_timestamp)
        val_start = test_start if val_timestamp is None else bisect_left(timestamps, val_timestamp)
        empty_validation = val_timestamp is not None and val_start == test_start
        if val_start == 0 or test_start == len(rows) or empty_validation:
            raise ValueError('Timestamp cutoffs must leave every requested split non-empty')
        self.val_timestamp = val_timestamp
        self.test_timestamp = test_timestamp
        self.train_size = val_start
        self.val_size = test_start - val_start
        self.test_size = len(rows) - test_start
        self.build_datasets(rows[:val_start], rows[test_start:], rows[val_start:test_start])
