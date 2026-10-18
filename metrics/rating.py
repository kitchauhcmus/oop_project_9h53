"""Metrics for explicit rating predictions."""

from math import sqrt


def _errors(actual, predicted):
    actual, predicted = list(actual), list(predicted)
    if not actual or len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same non-zero length")
    return [float(a) - float(p) for a, p in zip(actual, predicted)]


def mae(actual, predicted):
    """Mean absolute error."""
    errors = _errors(actual, predicted)
    return sum(abs(error) for error in errors) / len(errors)


def rmse(actual, predicted):
    """Root mean squared error."""
    errors = _errors(actual, predicted)
    return sqrt(sum(error * error for error in errors) / len(errors))
