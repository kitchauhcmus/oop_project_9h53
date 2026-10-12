import inspect
import os
import sys
from csv import writer
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from cornac.data import Dataset, Reader
from cornac.eval_methods import BaseMethod
from cornac.metrics import *
from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel

# --- Globals ---
model = None
train_set = None
metric_classnames = set()

ALLOWED_METRIC_NAMES = {
    name: obj
    for name, obj in inspect.getmembers(sys.modules[__name__])
    if inspect.isclass(obj) and obj.__module__.startswith("cornac.metrics")
}


def _safe_eval(metric_str: str):
    code = compile(metric_str, "<string>", "eval")
    for name in code.co_names:
        if name not in ALLOWED_METRIC_NAMES:
            raise NameError(f"Use of {name} not allowed")
    return eval(code, {"__builtins__": {}}, ALLOWED_METRIC_NAMES)


def _import_model_class(model_class: str):
    components = model_class.split(".")
    mod = __import__(".".join(components[:-1]), fromlist=[components[-1]])
    klass = getattr(mod, components[-1])
    return klass


def load_model():
    global model, train_set

    model_path = os.environ.get("MODEL_PATH")
    model_class = os.environ.get("MODEL_CLASS")
    train_set_path = os.environ.get("TRAIN_SET")

    if model_path is None:
        raise ValueError("MODEL_PATH environment variable is not set.")

    if model_class is None:
        raise ValueError("MODEL_CLASS environment variable is not set.")

    print(f"Loading the '{model_class}' model from '{model_path}'...")

    try:
        model = _import_model_class(model_class).load(model_path)
    except Exception:
        from cornac.models import Recommender

        model = Recommender.load(model_path)

    train_set = None
    if train_set_path is not None:
        train_set = Dataset.load(train_set_path)
    elif hasattr(model, "load_from") and os.path.exists(
        train_set_path := model.load_from + ".trainset"
    ):
        train_set = Dataset.load(train_set_path)

    print(
        "Model loaded"
        if train_set is None
        else "Model and train set loaded. Remove seen items with 'remove_seen=true'."
    )


# --- Schemas ---
class EvaluateQuery(BaseModel):
    metrics: List[str]
    data: Optional[List[Any]] = None
    exclude_unknowns: str = "true"
    rating_threshold: float = 1.0
    user_based: str = "true"


app = FastAPI(title="Cornac Recommendation Service")


@app.on_event("startup")
def startup_event():
    load_model()


@app.get("/recommend")
def recommend(
    uid: str = Query(..., description="User ID"),
    k: int = Query(-1, description="Top K recommendations"),
    remove_seen: bool = Query(
        False, description="Remove seen items from training set"
    ),
):
    global model, train_set

    if model is None:
        raise HTTPException(
            status_code=400, detail="Model is not yet loaded. Please try again later."
        )

    if remove_seen and train_set is None:
        raise HTTPException(
            status_code=400,
            detail="Unable to remove seen items. 'train_set' is not provided",
        )

    response = model.recommend(
        user_id=uid,
        k=k,
        remove_seen=remove_seen,
        train_set=train_set,
    )

    return {
        "recommendations": response,
        "query": {"uid": uid, "k": k, "remove_seen": remove_seen},
    }


@app.post("/feedback")
def add_feedback(
    uid: str = Query(..., description="User ID"),
    iid: str = Query(..., description="Item ID"),
    rating: float = Query(1.0, description="Rating value"),
):
    time_now = datetime.now(timezone.utc)
    data_fpath = "data/feedback.csv"

    os.makedirs(os.path.dirname(data_fpath), exist_ok=True)

    with open(data_fpath, "a+", newline="") as write_obj:
        csv_writer = writer(write_obj)
        csv_writer.writerow([uid, iid, rating, time_now])

    return {
        "message": "Feedback added",
        "data": {
            "uid": uid,
            "iid": iid,
            "rating": rating,
            "time": str(time_now),
        },
    }


@app.post("/evaluate")
def evaluate(query: EvaluateQuery):
    global model, train_set

    if model is None:
        raise HTTPException(
            status_code=400, detail="Model is not yet loaded. Please try again later."
        )

    if train_set is None:
        raise HTTPException(
            status_code=400,
            detail="Unable to evaluate. 'train_set' is not provided",
        )

    exclude_unknowns = query.exclude_unknowns.lower() == "true"
    user_based = query.user_based.lower() == "true"

    data = query.data if query.data else []
    data_fpath = "data/feedback.csv"

    if not data and os.path.exists(data_fpath):
        reader = Reader()
        data = reader.read(data_fpath, fmt="UIR", sep=",")

    if not data:
        raise HTTPException(
            status_code=400,
            detail="No feedback has been provided so far. No data available to evaluate the model.",
        )

    test_set = Dataset.build(
        data,
        fmt="UIR",
        global_uid_map=train_set.uid_map,
        global_iid_map=train_set.iid_map,
        exclude_unknowns=exclude_unknowns,
    )

    # Process metrics
    metrics = []
    for metric_str in query.metrics:
        try:
            metrics.append(_safe_eval(metric_str))
        except Exception:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid metric initiation: {metric_str}. Please input correct metrics (e.g., 'RMSE()', 'Recall(k=10)')",
            )

    rating_metrics, ranking_metrics = BaseMethod.organize_metrics(metrics)

    result = BaseMethod.eval(
        model=model,
        train_set=train_set,
        test_set=test_set,
        val_set=None,
        rating_threshold=query.rating_threshold,
        exclude_unknowns=exclude_unknowns,
        rating_metrics=rating_metrics,
        ranking_metrics=ranking_metrics,
        user_based=user_based,
        verbose=False,
    )

    metric_user_results = {}
    for metric, user_results in result.metric_user_results.items():
        metric_user_results[metric] = {
            train_set.user_ids[int(k)]: v for k, v in user_results.items()
        }

    return {
        "result": result.metric_avg_results,
        "user_result": metric_user_results,
    }