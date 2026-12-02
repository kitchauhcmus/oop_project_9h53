from bisect import bisect_left
from math import isfinite
from numbers import Integral, Real
from operator import itemgetter
import warnings

from .base_method import BaseMethod


class TimestampSplit(BaseMethod):
    """Split UIRT rows chronologically using cutoffs or sizes.

    All rows at a cutoff timestamp belong to the later split. Requested sizes
    may therefore change when multiple rows have the same timestamp.
    """

    def __init__(self, data, val_timestamp=None, test_timestamp=None,
                 test_size=None, val_size=None, fmt='UIRT', **kwargs):
        if fmt.upper() != 'UIRT':
            raise ValueError("TimestampSplit requires fmt='UIRT'")
        interactions = [] if data is None else list(data)
        if not interactions:
            raise ValueError('data must contain UIRT interactions')
        self._check_unique_pairs(interactions)
        super().__init__(data=interactions, fmt='UIRT', **kwargs)
        self._split(val_timestamp, test_timestamp, val_size, test_size)

    def _split(self, val_timestamp, test_timestamp, val_size, test_size):
        ordered = sorted(((self._extract_timestamp(row), row) for row in self.data), key=itemgetter(0))
        timestamps, rows = zip(*ordered)
        val_timestamp, test_timestamp = self._resolve_cutoffs(
            timestamps, val_timestamp, test_timestamp, val_size, test_size,
        )

        test_start = bisect_left(timestamps, test_timestamp)
        val_start = test_start if val_timestamp is None else bisect_left(timestamps, val_timestamp)
        if val_start == 0 or test_start == len(rows):
            raise ValueError('Timestamp cutoffs must leave train and test non-empty')
        if val_timestamp is not None and val_start == test_start:
            warnings.warn('No interactions in the validation window; val_set will be None.',
                          stacklevel=3)
        self.val_timestamp = val_timestamp
        self.test_timestamp = test_timestamp
        self.train_size = val_start
        self.val_size = test_start - val_start
        self.test_size = len(rows) - test_start
        self.build_datasets(rows[:val_start], rows[test_start:], rows[val_start:test_start])

    def _resolve_cutoffs(self, timestamps, val_timestamp, test_timestamp, val_size, test_size):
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
            return val_timestamp, test_timestamp

        n_train, n_val, n_test = self.validate_size(
            val_size, 0.2 if test_size is None else test_size, len(timestamps),
        )
        if not n_test:
            raise ValueError('test_size must produce at least one test interaction')
        val_timestamp = timestamps[n_train] if n_val else None
        return val_timestamp, timestamps[n_train + n_val]
