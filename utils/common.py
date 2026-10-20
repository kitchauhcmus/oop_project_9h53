"""Common helpers mirroring the utilities used by the team project."""

import numbers

import numpy as np


def safe_indexing(data, indices):
    """Select rows by integer indices from a sequence or array-like object."""
    if hasattr(data, "shape"):
        return data[indices]
    return [data[int(index)] for index in indices]


def validate_format(input_format, valid_formats):
    """Validate and return a supported interaction format."""
    if input_format not in valid_formats:
        raise ValueError(
            f"{input_format} data format is not in valid formats ({valid_formats})"
        )
    return input_format


def estimate_batches(input_size, batch_size):
    """Return the number of batches needed to cover input_size rows."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return int(np.ceil(input_size / batch_size))


def get_rng(seed=None):
    """Return a NumPy RandomState, accepting None, integer seeds, or RandomState."""
    if seed is None:
        return np.random.mtrand._rand
    if isinstance(seed, (numbers.Integral, np.integer)):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(f"{seed} cannot be used to create a numpy.random.RandomState")
