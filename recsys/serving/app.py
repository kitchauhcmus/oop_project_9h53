"""HTTP serving for the project's saved recommenders."""

import ast
import copy
import csv
import logging
import math
import os
from contextlib import asynccontextmanager
from csv import writer
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from typing import Annotated

from recsys.data import BasketDataset, Dataset, Reader
from recsys.eval_methods import BaseMethod
from recsys.metrics import (
    AUC, MAE, MSE, NDCG, Precision, RMSE, RankingMetric, RatingMetric, Recall,
)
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
_live_seen: dict[str, set[str]] = {}
_model_lock = RLock()
_feedback_lock = Lock()

ALLOWED_METRIC_NAMES = {
    "AUC": AUC,
    "NDCG": NDCG,
    "Recall": Recall,
    "Precision": Precision,
    "MAE": MAE,
    "MSE": MSE,
    "RMSE": RMSE,
}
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


def _feedback_path():
    return Path(os.environ.get("FEEDBACK_PATH", "data/feedback.csv"))


def _replay_feedback_into_live_seen() -> dict[str, set[str]]:
    """Rebuild in-memory live_seen map from persisted feedback CSV on startup."""
    replayed: dict[str, set[str]] = {}
    data_fpath = _feedback_path()
    with _feedback_lock:
        if not data_fpath.exists():
            return replayed
        try:
            with data_fpath.open("r", encoding="utf-8", newline="") as read_obj:
                for row in csv.reader(read_obj):
                    if len(row) < 2:
                        continue
                    uid, iid = row[0].strip(), row[1].strip()
                    if uid and iid:
                        replayed.setdefault(uid, set()).add(iid)
        except OSError:
            logger.warning("Could not replay feedback log from %s", data_fpath)
    return replayed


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
    replayed = _replay_feedback_into_live_seen()
    # Publish state atomically only after loading and validation succeed.
    with _model_lock:
        model, train_set = loaded_model, loaded_train_set
        _live_seen.clear()
        _live_seen.update(replayed)


# --- Schemas ---
class EvaluateQuery(BaseModel):
    metrics: Annotated[list[str], Field(min_length=1)]
    data: list[tuple[str, str, FiniteFloat]] | None = None
    exclude_unknowns: bool = True
    rating_threshold: FiniteFloat = 1.0


class WithinBasketQuery(BaseModel):
    uid: str | None = None
    current_basket: Annotated[list[str], Field(min_length=1)]
    k: Annotated[int, Field(gt=0)] = 10


class NextItemQuery(BaseModel):
    uid: str | None = None
    recent_items: Annotated[list[str], Field(min_length=1)]
    k: Annotated[int, Field(gt=0)] = 10
    remove_seen: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, train_set
    load_model()
    try:
        yield
    finally:
        with _model_lock:
            model, train_set = None, None
            _live_seen.clear()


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


@app.get("/recommend")
def recommend(
    uid: str = Query(..., min_length=1, description="User ID"),
    k: int = Query(10, gt=0, description="Top K recommendations"),
    remove_seen: bool = Query(
        False, description="Remove seen items from training set and live feedback"
    ),
    fallback_popular: bool = Query(
        False, description="Fallback to global item popularity for unknown users"
    ),
):
    fallback_used = False
    with _model_lock:
        current_model = _require_model()
        current_train_set = train_set or current_model.train_set
        live_items = set(_live_seen.get(uid, ())) if remove_seen else set()
        try:
            if uid not in current_train_set.uid_map:
                if not fallback_popular:
                    raise HTTPException(status_code=404, detail=f"Unknown user: {uid}")
                fallback_used = True
                _, i_arr, _ = current_train_set.uir_tuple
                counts: dict[int, int] = {}
                for item_idx in i_arr:
                    idx = int(item_idx)
                    counts[idx] = counts.get(idx, 0) + 1
                max_count = max(counts.values()) if counts else 1
                ranked_items = sorted(
                    range(current_train_set.num_items),
                    key=lambda idx: (-counts.get(idx, 0), idx),
                )
                response = []
                for idx in ranked_items:
                    raw_iid = current_train_set.to_raw_iid(idx)
                    if raw_iid in live_items:
                        continue
                    response.append((raw_iid, float(counts.get(idx, 0)) / float(max_count)))
                    if len(response) >= k:
                        break
            elif hasattr(current_model, "rank_basket") and hasattr(current_train_set, "baskets"):
                inner_uid = current_train_set.to_inner_uid(uid)
                history = current_train_set.baskets.get(inner_uid, ())
                all_iids = list(range(current_train_set.num_items))
                ranked_iids, scores = current_model.rank_basket(
                    inner_uid, all_iids, history_baskets=history
                )
                excluded = set(live_items)
                if remove_seen:
                    for basket in history:
                        for inner_iid in basket:
                            excluded.add(current_train_set.to_raw_iid(int(inner_iid)))
                response = []
                for idx in ranked_iids:
                    score_val = float(scores[int(idx)])
                    if not math.isfinite(score_val):
                        continue
                    raw_iid = current_train_set.to_raw_iid(int(idx))
                    if raw_iid in excluded:
                        continue
                    response.append((raw_iid, score_val))
                    if len(response) >= k:
                        break
            elif remove_seen and live_items:
                fetch_k = min(current_train_set.num_items, k + len(live_items))
                raw_recs = current_model.recommend(
                    raw_uid=uid, top_k=fetch_k, remove_seen=True
                )
                response = [
                    (raw_iid, score)
                    for raw_iid, score in raw_recs
                    if raw_iid not in live_items
                ][:k]
            else:
                response = current_model.recommend(
                    raw_uid=uid, top_k=k, remove_seen=remove_seen
                )
        except UnknownEntityError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except InvalidParameterError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    result = {
        "recommendations": response,
        "query": {"uid": uid, "k": k, "remove_seen": remove_seen},
    }
    if fallback_used:
        result["fallback"] = True
    return result


@app.post("/recommend/within-basket")
def recommend_within_basket(query: WithinBasketQuery):
    with _model_lock:
        current_model = _require_model()
        current_train_set = train_set or current_model.train_set
        try:
            if hasattr(current_model, "recommend_within_basket"):
                response = current_model.recommend_within_basket(
                    current_basket=query.current_basket,
                    top_k=query.k,
                    raw_uid=query.uid,
                )
            else:
                if query.uid is None or query.uid not in current_train_set.uid_map:
                    raise HTTPException(
                        status_code=404, detail=f"Unknown user: {query.uid}"
                    )
                excluded = set(query.current_basket)
                fetch_k = min(current_train_set.num_items, query.k + len(excluded))
                raw_recs = current_model.recommend(
                    raw_uid=query.uid, top_k=fetch_k, remove_seen=False
                )
                response = [
                    (raw_iid, score)
                    for raw_iid, score in raw_recs
                    if raw_iid not in excluded
                ][:query.k]
        except UnknownEntityError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except InvalidParameterError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "recommendations": response,
        "query": query.model_dump(),
    }


@app.post("/recommend/next-item")
def recommend_next_item(query: NextItemQuery):
    with _model_lock:
        current_model = _require_model()
        current_train_set = train_set or current_model.train_set
        try:
            if hasattr(current_model, "recommend_next_item"):
                response = current_model.recommend_next_item(
                    recent_items=query.recent_items,
                    top_k=query.k,
                    raw_uid=query.uid,
                    remove_seen=query.remove_seen,
                )
            else:
                if query.uid is None or query.uid not in current_train_set.uid_map:
                    raise HTTPException(
                        status_code=404, detail=f"Unknown user: {query.uid}"
                    )
                response = current_model.recommend(
                    raw_uid=query.uid,
                    top_k=query.k,
                    remove_seen=query.remove_seen,
                )
        except UnknownEntityError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except InvalidParameterError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "recommendations": response,
        "query": query.model_dump(),
    }


@app.post("/feedback")
def add_feedback(
    uid: str = Query(..., min_length=1, description="User ID"),
    iid: str = Query(..., min_length=1, description="Item ID"),
    rating: float = Query(1.0, description="Rating value"),
    basket_id: str | None = Query(None, description="Optional basket ID"),
):
    if not math.isfinite(rating):
        raise HTTPException(status_code=422, detail="Rating must be a finite number.")
    time_now = datetime.now(timezone.utc).isoformat()
    data_fpath = _feedback_path()
    row = [uid, iid, rating, time_now] if basket_id is None else [uid, iid, rating, time_now, basket_id]
    with _feedback_lock:
        data_fpath.parent.mkdir(parents=True, exist_ok=True)
        with data_fpath.open("a", encoding="utf-8", newline="") as write_obj:
            writer(write_obj).writerow(row)

    partial_fit_applied = False
    with _model_lock:
        _live_seen.setdefault(uid, set()).add(iid)
        current_model = model
        if current_model is not None:
            try:
                current_model.partial_fit(uid, iid, rating)
                partial_fit_applied = True
            except (NotImplementedError, UnknownEntityError, ModelNotFittedError):
                partial_fit_applied = False

    payload = {
        "uid": uid,
        "iid": iid,
        "rating": rating,
        "time": str(time_now),
    }
    if basket_id is not None:
        payload["basket_id"] = basket_id

    return {
        "message": "Feedback added",
        "partial_fit_applied": partial_fit_applied,
        "data": payload,
    }


def _parse_timestamp_int(raw_ts: str, default_ts: int) -> int:
    """Parse ISO-8601 or integer timestamp string into an integer epoch second."""
    text = raw_ts.strip()
    if not text:
        return default_ts
    try:
        return int(float(text))
    except ValueError:
        pass
    try:
        return int(datetime.fromisoformat(text).timestamp())
    except ValueError:
        return default_ts


@app.post("/retrain")
def retrain(
    persist: bool = Query(
        False, description="Atomically persist retrained model to MODEL_PATH"
    ),
):
    global model, train_set

    with _model_lock:
        current_model = _require_model()
        current_train_set = train_set or current_model.train_set
        model_snapshot = copy.deepcopy(current_model)
        user_ids = list(current_train_set.user_ids)
        item_ids = list(current_train_set.item_ids)
        u_arr, i_arr, r_arr = current_train_set.uir_tuple
        is_basket = isinstance(current_train_set, BasketDataset) or hasattr(current_train_set, "baskets")
        base_baskets = getattr(current_train_set, "baskets", None) if is_basket else None
        base_basket_ts = getattr(current_train_set, "basket_timestamps", None) if is_basket else None
        base_timestamps = getattr(current_train_set, "timestamps", None)

    feedback_rows: list[list[str]] = []
    data_fpath = _feedback_path()
    with _feedback_lock:
        if data_fpath.exists():
            with data_fpath.open("r", encoding="utf-8", newline="") as read_obj:
                for row in csv.reader(read_obj):
                    if len(row) >= 3:
                        feedback_rows.append(row)

    if is_basket and isinstance(base_baskets, dict):
        ubit_rows: list[tuple[str, str, str, int]] = []
        max_ts = 0
        for u_idx, baskets_for_u in base_baskets.items():
            raw_u = str(user_ids[int(u_idx)])
            ts_seq = base_basket_ts.get(u_idx, ()) if isinstance(base_basket_ts, dict) else ()
            for b_pos, basket in enumerate(baskets_for_u):
                b_ts = int(ts_seq[b_pos]) if b_pos < len(ts_seq) else b_pos + 1
                max_ts = max(max_ts, b_ts)
                bid = f"base_{u_idx}_{b_pos}"
                for i_idx in basket:
                    ubit_rows.append((raw_u, bid, str(item_ids[int(i_idx)]), b_ts))
        for row_idx, row in enumerate(feedback_rows):
            raw_u, raw_i = row[0].strip(), row[1].strip()
            if not raw_u or not raw_i:
                continue
            max_ts += 1
            b_ts = _parse_timestamp_int(row[3], max_ts) if len(row) >= 4 else max_ts
            bid = row[4].strip() if len(row) >= 5 and row[4].strip() else f"fb_{row_idx}"
            ubit_rows.append((raw_u, bid, raw_i, b_ts))
        if not ubit_rows:
            raise HTTPException(status_code=400, detail="No training data available for retraining.")
        new_train_set = BasketDataset.build(ubit_rows, fmt="UBIT")
    elif base_timestamps is not None:
        merged_uirt: dict[tuple[str, str], tuple[float, int]] = {}
        max_ts = 0
        for u_idx, i_idx, r_val, ts_val in zip(u_arr, i_arr, r_arr, base_timestamps):
            ts_int = int(ts_val)
            max_ts = max(max_ts, ts_int)
            merged_uirt[(str(user_ids[int(u_idx)]), str(item_ids[int(i_idx)]))] = (float(r_val), ts_int)
        for row in feedback_rows:
            raw_u, raw_i = row[0].strip(), row[1].strip()
            if not raw_u or not raw_i:
                continue
            try:
                raw_r = float(row[2])
            except ValueError:
                continue
            if not math.isfinite(raw_r):
                continue
            max_ts += 1
            ts_int = _parse_timestamp_int(row[3], max_ts) if len(row) >= 4 else max_ts
            merged_uirt[(raw_u, raw_i)] = (raw_r, ts_int)
        if not merged_uirt:
            raise HTTPException(status_code=400, detail="No training data available for retraining.")
        new_train_set = Dataset.build(
            [(raw_u, raw_i, raw_r, ts_int) for (raw_u, raw_i), (raw_r, ts_int) in merged_uirt.items()],
            fmt="UIRT",
        )
    else:
        merged: dict[tuple[str, str], float] = {}
        for u_idx, i_idx, r_val in zip(u_arr, i_arr, r_arr):
            merged[(str(user_ids[int(u_idx)]), str(item_ids[int(i_idx)]))] = float(r_val)
        for row in feedback_rows:
            raw_u, raw_i = row[0].strip(), row[1].strip()
            if not raw_u or not raw_i:
                continue
            try:
                raw_r = float(row[2])
            except ValueError:
                continue
            if math.isfinite(raw_r):
                merged[(raw_u, raw_i)] = raw_r
        if not merged:
            raise HTTPException(status_code=400, detail="No training data available for retraining.")
        new_train_set = Dataset.build(
            [(raw_u, raw_i, raw_r) for (raw_u, raw_i), raw_r in merged.items()],
            fmt="UIR",
        )

    model_snapshot.fit(new_train_set)

    persisted = False
    if persist:
        model_path = os.environ.get("MODEL_PATH")
        if model_path:
            target = Path(model_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_stem = target.with_name(f"{target.stem}.retrain_tmp")
            saved_tmp = Path(model_snapshot.save(str(tmp_stem)))
            os.replace(saved_tmp, target)
            persisted = True

    with _model_lock:
        model, train_set = model_snapshot, new_train_set
        _live_seen.clear()

    return {
        "message": "Model retrained",
        "num_users": new_train_set.num_users,
        "num_items": new_train_set.num_items,
        "num_ratings": new_train_set.num_ratings,
        "persisted": persisted,
    }


def _json_score(value):
    """Represent undefined metrics as JSON null."""
    value = float(value)
    return value if math.isfinite(value) else None


@app.post("/evaluate")
def evaluate(query: EvaluateQuery):
    with _model_lock:
        current_model = _require_model()
        current_train_set = train_set
        if current_train_set is None:
            raise HTTPException(status_code=503, detail="Training set is not loaded.")

    try:
        metrics = [_safe_eval(metric) for metric in query.metrics]
        organized_metrics = BaseMethod.organize_metrics(metrics)
        ranking_metrics = [m for m in organized_metrics if isinstance(m, RankingMetric)]
        rating_metrics = [m for m in organized_metrics if isinstance(m, RatingMetric)]
    except (ValueError, TypeError, SyntaxError) as error:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid metrics. Use AUC(), NDCG(k=10), Recall(k=10), "
                "Precision(k=10), MAE(), MSE(), or RMSE()."
            ),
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
        with _model_lock:
            result = BaseMethod.eval(
                model=current_model,
                train_set=current_train_set,
                test_set=test_set,
                val_set=None,
                rating_threshold=query.rating_threshold,
                exclude_unknowns=query.exclude_unknowns,
                ranking_metrics=ranking_metrics,
                rating_metrics=rating_metrics,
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
