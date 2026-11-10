"""Verify common exception handling and compatibility for public callers."""

import pytest

from recsys.exceptions import (
    DataError, DataFormatError, EvaluationDataError, InvalidParameterError,
    ModelNotFittedError, RecommendationError, RecSysException, UnknownEntityError,
)


@pytest.mark.parametrize("exception_type", [
    DataError, DataFormatError, EvaluationDataError, InvalidParameterError,
    ModelNotFittedError, RecommendationError, UnknownEntityError,
])
def test_domain_errors_can_be_caught_through_the_common_base(exception_type):
    with pytest.raises(RecSysException, match="failure"):
        raise exception_type("failure")


@pytest.mark.parametrize("parent", [DataError, RecommendationError, ValueError])
def test_malformed_rows_retain_compatible_exception_handlers(parent):
    with pytest.raises(parent, match="invalid row"):
        raise DataFormatError("invalid row")


@pytest.mark.parametrize("parent", [DataError, ValueError])
def test_evaluation_input_errors_retain_value_error_compatibility(parent):
    with pytest.raises(parent, match="unknown ID"):
        raise EvaluationDataError("unknown ID")
