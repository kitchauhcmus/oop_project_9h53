"""Reproducible random train/test splitting."""

import random


def ratio_split(interactions, test_size=0.2, seed=42):
    """Split interactions randomly and return ``(train, test)`` lists."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rows = list(interactions)
    if len(rows) < 2:
        raise ValueError("At least two interactions are required")
    random.Random(seed).shuffle(rows)
    test_count = min(len(rows) - 1, max(1, round(len(rows) * test_size)))
    return rows[test_count:], rows[:test_count]
