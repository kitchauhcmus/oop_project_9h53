"""Project-specific exceptions."""


class RecommendationError(Exception):
    """Base class for recommendation project errors."""


class DataFormatError(RecommendationError, ValueError):
    """Raised when input data does not match the expected format."""
