"""Domain exceptions, independent of HTTP status codes and FastAPI.

Serving translates expected errors according to the operation being performed.
An unexpected model or storage failure remains a server error.
"""


class RecSysException(Exception):
    """Base class for the project's domain exceptions."""


class DataError(RecSysException):
    """Required data is missing, empty, or invalid."""


class InvalidParameterError(RecSysException):
    """A model configuration or query parameter is invalid."""


class ModelNotFittedError(RecSysException):
    """An operation requires a fitted model and its training data."""


class UnknownEntityError(RecSysException):
    """A requested user or item is absent from the training data."""


class RecommendationError(RecSysException):
    """A recommendation operation failed; retained as a compatibility base."""


class DataFormatError(DataError, RecommendationError, ValueError):
    """An interaction row is malformed; also catchable as ValueError."""


class EvaluationDataError(DataError, ValueError):
    """Evaluation input violates the protocol; also catchable as ValueError."""
