"""HTTP serving for the project's saved recommenders."""

import ast
import logging
import math
import os
from contextlib import asynccontextmanager
from csv import writer
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated

from recsys.data import Dataset, Reader
from recsys.eval_methods import BaseMethod
from recsys.metrics import AUC, NDCG, Recall
from recsys.exceptions import (
    DataError, EvaluationDataError, InvalidParameterError,
    ModelNotFittedError, UnknownEntityError,
)
from recsys.models import BaseRecommender
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, FiniteFloat

# --- Globals ---
model = None
train_set = None
_feedback_lock = Lock()

ALLOWED_METRIC_NAMES = {"AUC": AUC, "NDCG": NDCG, "Recall": Recall}
logger = logging.getLogger(__name__)


def _safe_eval(metric_str: str):
    """Parse an allowed metric constructor with literal arguments only."""
    expression = ast.parse(metric_str, mode="eval").body
    if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name):
        raise ValueError("Expected a metric constructor")
    constructor = ALLOWED_METRIC_NAMES.get(expression.func.id)
    if constructor is None or any(keyword.arg is None for keyword in expression.keywords):
        raise ValueError("Unsupported metric constructor")
    args = [ast.literal_eval(arg) for arg in expression.args]
    kwargs = {}
    for keyword in expression.keywords:
        if keyword.arg in kwargs:
            raise ValueError("Duplicate metric argument")
        kwargs[keyword.arg] = ast.literal_eval(keyword.value)
    return constructor(*args, **kwargs)


def load_model():
    global model, train_set

    model_path = os.environ.get("MODEL_PATH")
    if not model_path:
        raise ValueError("MODEL_PATH environment variable is not set.")

    loaded_model = BaseRecommender.load(model_path)
    if not isinstance(loaded_model, BaseRecommender):
        raise ValueError("MODEL_PATH must contain a project BaseRecommender model.")
    loaded_train_set = loaded_model.train_set
    train_set_path = os.environ.get("TRAIN_SET")
    if train_set_path:
        provided_train_set = Dataset.load(train_set_path)
        if (provided_train_set.uid_map != loaded_train_set.uid_map
                or provided_train_set.iid_map != loaded_train_set.iid_map):
            raise ValueError("TRAIN_SET ID mappings must match the saved model's training set.")
        loaded_train_set = provided_train_set
    # Publish state only after loading and validation succeed.
    model, train_set = loaded_model, loaded_train_set


# --- Schemas ---
class EvaluateQuery(BaseModel):
    metrics: Annotated[list[str], Field(min_length=1)]
    data: list[tuple[str, str, FiniteFloat]] | None = None
    exclude_unknowns: bool = True
    rating_threshold: FiniteFloat = 1.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, train_set
    load_model()
    try:
        yield
    finally:
        model, train_set = None, None


app = FastAPI(title="Recommendation Service by 9h53", lifespan=lifespan)


@app.exception_handler(ModelNotFittedError)
async def model_not_fitted_handler(request: Request, error: ModelNotFittedError):
    return JSONResponse(status_code=503, content={"detail": str(error)})


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, error: Exception):
    """Log unexpected failures without exposing internal details to clients."""
    logger.error(
        "Unhandled error during %s %s", request.method, request.url.path,
        exc_info=(type(error), error, error.__traceback__),
    )
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _require_model():
    current_model = model
    if current_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    # The public property validates both fitted state and embedded training data,
    # even when evaluation would skip every user and never call model.rank().
    _ = current_model.train_set
    return current_model


def _feedback_path():
    return Path(os.environ.get("FEEDBACK_PATH", "data/feedback.csv"))


@app.get("/recommend")
def recommend(
    uid: str = Query(..., min_length=1, description="User ID"),
    k: int = Query(10, gt=0, description="Top K recommendations"),
    remove_seen: bool = Query(
        False, description="Remove seen items from training set"
    ),
):
    current_model = _require_model()
    try:
        if uid not in current_model.train_set.uid_map:
            raise HTTPException(status_code=404, detail=f"Unknown user: {uid}")
        response = current_model.recommend(raw_uid=uid, top_k=k, remove_seen=remove_seen)
    except UnknownEntityError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except InvalidParameterError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "recommendations": response,
        "query": {"uid": uid, "k": k, "remove_seen": remove_seen},
    }


@app.post("/feedback")
def add_feedback(
    uid: str = Query(..., min_length=1, description="User ID"),
    iid: str = Query(..., min_length=1, description="Item ID"),
    rating: float = Query(1.0, description="Rating value"),
):
    if not math.isfinite(rating):
        raise HTTPException(status_code=422, detail="Rating must be a finite number.")
    time_now = datetime.now(timezone.utc).isoformat()
    data_fpath = _feedback_path()
    with _feedback_lock:
        data_fpath.parent.mkdir(parents=True, exist_ok=True)
        with data_fpath.open("a", encoding="utf-8", newline="") as write_obj:
            writer(write_obj).writerow([uid, iid, rating, time_now])

    return {
        "message": "Feedback added",
        "data": {
            "uid": uid,
            "iid": iid,
            "rating": rating,
            "time": str(time_now),
        },
    }


def _json_score(value):
    """Represent undefined metrics as JSON null."""
    value = float(value)
    return value if math.isfinite(value) else None


@app.post("/evaluate")
def evaluate(query: EvaluateQuery):
    current_model = _require_model()
    current_train_set = train_set
    if current_train_set is None:
        raise HTTPException(status_code=503, detail="Training set is not loaded.")
    try:
        metrics = [_safe_eval(metric) for metric in query.metrics]
        ranking_metrics = BaseMethod.organize_metrics(metrics)
    except (ValueError, TypeError, SyntaxError) as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid metrics. Use AUC(), NDCG(k=10), or Recall(k=10).",
        ) from error

    data = query.data
    try:
        # Only omitted data falls back to stored feedback.
        if data is None:
            data_fpath = _feedback_path()
            with _feedback_lock:
                data = Reader().read(data_fpath, fmt="UIR", sep=",") if data_fpath.exists() else []
        if not data:
            raise ValueError("No feedback available to evaluate the model.")
        if any(not math.isfinite(float(row[2])) for row in data):
            raise ValueError("Feedback ratings must be finite numbers.")
        test_set = Dataset.build(
            data, fmt="UIR",
            global_uid_map=current_train_set.uid_map.copy(),
            global_iid_map=current_train_set.iid_map.copy(),
            exclude_unknowns=query.exclude_unknowns,
        )
    except (ValueError, DataError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    # Only protocol-specific input failures become 400 here. ValueError or
    # DataError from model/metric execution is an internal failure, not bad input.
    try:
        result = BaseMethod.eval(
            model=current_model, train_set=current_train_set, test_set=test_set, val_set=None,
            rating_threshold=query.rating_threshold,
            exclude_unknowns=query.exclude_unknowns, ranking_metrics=ranking_metrics,
        )
    except EvaluationDataError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    user_ids = current_train_set.user_ids
    return {
        "result": {name: _json_score(score) for name, score in result.metric_avg_results.items()},
        "user_result": {
            name: {str(user_ids[int(uid)]): _json_score(score) for uid, score in scores.items()}
            for name, scores in result.metric_user_results.items()
        },
    }
