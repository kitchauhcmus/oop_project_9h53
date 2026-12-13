from abc import ABC, abstractmethod
from datetime import datetime
from numbers import Integral, Real
import os
from pathlib import Path
import pickle
import numpy as np
from typing import Any, List, Set, Tuple
from recsys.exceptions import DataError, InvalidParameterError, ModelNotFittedError, UnknownEntityError
from recsys.utils import get_cache_dir


class BaseRecommender(ABC):
    """
    Lớp cơ sở trừu tượng cho mọi mô hình gợi ý (Recommendation Models).
    """
    def __init__(self, name: str, verbose: bool = False):
        self._validate_name_and_verbose(name, verbose)
        self._name = name
        self._is_fitted: bool = False
        self._train_set: Any = None
        self._val_set: Any = None
        self._verbose: bool = bool(verbose)

    @staticmethod
    def _validate_name_and_verbose(name: Any, verbose: Any) -> None:
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or Path(name).name != name
        ):
            raise InvalidParameterError("name phải là chuỗi tên model hợp lệ và không chứa ký tự đường dẫn.")
        if not isinstance(verbose, (bool, np.bool_)):
            raise InvalidParameterError("verbose phải là kiểu boolean.")

    @staticmethod
    def _validate_early_stopping(early_stopping: Any, patience: Any, min_delta: Any) -> None:
        if not isinstance(early_stopping, (bool, np.bool_)):
            raise InvalidParameterError("early_stopping phải là kiểu boolean.")
        if isinstance(patience, (bool, np.bool_)) or not isinstance(patience, Integral) or patience < 1:
            raise InvalidParameterError("patience phải là số nguyên >= 1.")
        if (
            isinstance(min_delta, (bool, np.bool_))
            or not isinstance(min_delta, Real)
            or not np.isfinite(min_delta)
            or min_delta < 0
        ):
            raise InvalidParameterError("min_delta phải là số thực hữu hạn không âm.")

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def train_set(self) -> Any:
        self._check_fitted()
        return self._train_set

    def _check_fitted(self) -> None:
        if not self._is_fitted or self._train_set is None:
            raise ModelNotFittedError(f"Mô hình '{self._name}' chưa được huấn luyện. Hãy gọi fit() trước.")

    @staticmethod
    def _extract_triplets(train_set: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if hasattr(train_set, "triplet_arrays"):
            return train_set.triplet_arrays
        if hasattr(train_set, "uir_tuple"):
            u, i, r = train_set.uir_tuple
            return np.asarray(u, dtype=np.int32), np.asarray(i, dtype=np.int32), np.asarray(r, dtype=np.float32)
        raise DataError("Dataset không hợp lệ hoặc không chứa dữ liệu tương tác (u, i, r).")

    @staticmethod
    def _get_global_mean(train_set: Any, ratings: np.ndarray) -> float:
        if hasattr(train_set, "global_mean"):
            return float(train_set.global_mean)
        return float(np.mean(ratings)) if len(ratings) > 0 else 0.0

    def _to_inner_uid(self, raw_uid: str) -> int:
        if hasattr(self._train_set, "to_inner_uid"):
            try:
                return self._train_set.to_inner_uid(raw_uid)
            except (KeyError, TypeError, ValueError):
                pass
        if hasattr(self._train_set, "uid_map"):
            uid_map = self._train_set.uid_map
            try:
                if raw_uid in uid_map:
                    return int(uid_map[raw_uid])
                if str(raw_uid) in uid_map:
                    return int(uid_map[str(raw_uid)])
            except TypeError:
                pass
        raise UnknownEntityError(f"User ID '{raw_uid}' không tồn tại trong tập huấn luyện.")

    def _to_inner_iid(self, raw_iid: str) -> int:
        if hasattr(self._train_set, "to_inner_iid"):
            try:
                return self._train_set.to_inner_iid(raw_iid)
            except (KeyError, TypeError, ValueError):
                pass
        if hasattr(self._train_set, "iid_map"):
            iid_map = self._train_set.iid_map
            try:
                if raw_iid in iid_map:
                    return int(iid_map[raw_iid])
                if str(raw_iid) in iid_map:
                    return int(iid_map[str(raw_iid)])
            except TypeError:
                pass
        raise UnknownEntityError(f"Item ID '{raw_iid}' không tồn tại trong tập huấn luyện.")

    def _to_raw_iid(self, inner_iid: int) -> str:
        if hasattr(self._train_set, "to_raw_iid"):
            return self._train_set.to_raw_iid(inner_iid)
        if hasattr(self._train_set, "item_ids"):
            return str(list(self._train_set.item_ids)[inner_iid])
        return str(inner_iid)

    def _get_seen_items(self, inner_uid: int) -> Set[int]:
        if hasattr(self._train_set, "get_seen_items"):
            return self._train_set.get_seen_items(inner_uid)
        u_indices, i_indices, _ = self._extract_triplets(self._train_set)
        return set(i_indices[u_indices == inner_uid].tolist())

    @staticmethod
    def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
        if len(scores) == 0 or k <= 0:
            return np.empty(0, dtype=np.int64)
        if k >= len(scores):
            return np.argsort(-scores, kind="stable")
        part = np.argpartition(-scores, k - 1)[:k]
        return part[np.argsort(-scores[part], kind="stable")]

    @staticmethod
    def _rank_candidates(
        all_scores: np.ndarray,
        item_indices: List[int] | np.ndarray | None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if item_indices is None:
            ranked_items = np.argsort(all_scores)[::-1]
            return ranked_items, all_scores
        sub_indices = np.asarray(item_indices, dtype=np.int32)
        sub_scores = all_scores[sub_indices]
        ranked_order = np.argsort(sub_scores)[::-1]
        return sub_indices[ranked_order], sub_scores

    def _validate_user_idx(self, user_idx: Any, allow_none: bool = False) -> int | None:
        if user_idx is None:
            if allow_none:
                return None
            raise UnknownEntityError(f"user_idx={user_idx} nằm ngoài phạm vi.")
        if (
            isinstance(user_idx, (bool, np.bool_))
            or not isinstance(user_idx, (int, np.integer))
            or user_idx < 0
            or user_idx >= self._train_set.num_users
        ):
            raise UnknownEntityError(f"user_idx={user_idx} nằm ngoài phạm vi.")
        return int(user_idx)

    def _validate_item_indices(self, item_indices: Any) -> np.ndarray:
        if item_indices is None:
            return np.arange(self._train_set.num_items, dtype=np.int32)
        arr = np.asarray(item_indices)
        if arr.size == 0:
            return np.empty(0, dtype=np.int64)
        if arr.dtype.kind not in {"i", "u"}:
            raise UnknownEntityError("item_indices phải chứa các chỉ số nguyên hợp lệ.")
        indices = arr.astype(np.int64, copy=False).ravel()
        if np.any(indices < 0) or np.any(indices >= self._train_set.num_items):
            raise UnknownEntityError("item_indices chứa phần tử nằm ngoài phạm vi.")
        return indices

    def _validation_triplets(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        val_set = getattr(self, "_val_set", None)
        if val_set is None:
            return None
        try:
            u_raw, i_raw, r_raw = self._extract_triplets(val_set)
        except (DataError, AttributeError, TypeError, ValueError):
            return None
        u_arr = np.asarray(u_raw)
        i_arr = np.asarray(i_raw)
        r_arr = np.asarray(r_raw)
        if u_arr.size == 0 or i_arr.size == 0 or r_arr.size == 0:
            return None
        if u_arr.ndim != 1 or i_arr.ndim != 1 or r_arr.ndim != 1:
            return None
        if not (len(u_arr) == len(i_arr) == len(r_arr)):
            return None
        if u_arr.dtype.kind not in {"i", "u"} or i_arr.dtype.kind not in {"i", "u"} or r_arr.dtype.kind == "b":
            return None
        try:
            u = u_arr.astype(np.int64, copy=False)
            i = i_arr.astype(np.int64, copy=False)
            r = r_arr.astype(np.float64, copy=False)
        except (TypeError, ValueError):
            return None
        mask = (
            (u >= 0)
            & (u < self._train_set.num_users)
            & (i >= 0)
            & (i < self._train_set.num_items)
            & np.isfinite(r)
        )
        if not np.any(mask):
            return None
        return u[mask], i[mask], r[mask]

    def fit(self, train_set: Any, val_set: Any = None) -> "BaseRecommender":
        if train_set is None:
            raise DataError("Tập dữ liệu huấn luyện không được phép None.")
        try:
            u_idx, _, _ = self._extract_triplets(train_set)
        except (AttributeError, TypeError, ValueError) as error:
            raise DataError("Invalid training dataset.") from error
        if len(u_idx) == 0:
            raise DataError("Tập dữ liệu huấn luyện không được rỗng.")

        # A failed refit may leave partially replaced parameters. Block scoring
        # until training completes successfully, even if an earlier fit succeeded.
        self._is_fitted = False
        self._train_set = train_set
        self._val_set = val_set
        try:
            self._fit_internal(train_set)
        finally:
            self._val_set = None
        self._is_fitted = True
        return self

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "BaseRecommender":
        """Incrementally update model state with a single interaction (optional)."""
        raise NotImplementedError(f"Model '{self._name}' does not support incremental partial_fit().")

    @staticmethod
    def _validate_partial_fit_rating(rating: Any) -> float:
        if isinstance(rating, (bool, np.bool_)):
            raise InvalidParameterError("rating must be a finite numeric value.")
        try:
            value = float(rating)
        except (TypeError, ValueError) as error:
            raise InvalidParameterError("rating must be a finite numeric value.") from error
        if not np.isfinite(value):
            raise InvalidParameterError("rating must be a finite numeric value.")
        return value

    @abstractmethod
    def _fit_internal(self, train_set: Any) -> None:
        pass

    @abstractmethod
    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        pass

    def score(self, user_idx: int, item_idx: int | None = None) -> np.ndarray | float:
        self._check_fitted()
        inner_uid = self._validate_user_idx(user_idx, allow_none=False)
        all_scores = self._score_all_items(inner_uid)
        if item_idx is None:
            return all_scores
        if isinstance(item_idx, (bool, np.bool_)) or not isinstance(item_idx, (int, np.integer)) or item_idx < 0 or item_idx >= self._train_set.num_items:
            raise UnknownEntityError(f"item_idx={item_idx} nằm ngoài phạm vi.")
        return float(all_scores[int(item_idx)])

    def rank(
        self,
        user_idx: int,
        item_indices: List[int] | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        all_scores = self.score(user_idx, item_idx=None).copy()
        return self._rank_candidates(all_scores, item_indices)

    def predict(self, raw_uid: str, raw_iid: str) -> float:
        self._check_fitted()
        inner_uid = self._to_inner_uid(raw_uid)
        inner_iid = self._to_inner_iid(raw_iid)
        return float(self.score(inner_uid, inner_iid))

    def recommend(
        self,
        raw_uid: str,
        top_k: int = 10,
        remove_seen: bool = True
    ) -> List[Tuple[str, float]]:
        self._check_fitted()
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise InvalidParameterError(f"Tham số top_k phải là số nguyên dương, nhận được: {top_k}")

        if not isinstance(remove_seen, (bool, np.bool_)):
            raise InvalidParameterError("remove_seen must be a boolean.")

        inner_uid = self._to_inner_uid(raw_uid)
        scores = self._score_all_items(inner_uid).copy()

        if remove_seen:
            for seen_iid in self._get_seen_items(inner_uid):
                scores[seen_iid] = -np.inf

        k = min(top_k, self._train_set.num_items)
        top_indices = self._top_k_indices(scores, k)

        results = []
        for idx in top_indices:
            if scores[idx] == -np.inf:
                break
            results.append((self._to_raw_iid(int(idx)), float(scores[idx])))
        return results

    def save(self, save_dir=None) -> str:
        if save_dir is None:
            save_dir = get_cache_dir() / "model_weights"

        model_dir = os.path.join(save_dir, self.name)
        os.makedirs(model_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        model_file = os.path.join(model_dir, "{}.pkl".format(timestamp))

        with open(model_file, "wb") as output:
            pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
        if self._verbose:
            print("{} model is saved to {}".format(self.name, model_file))

        return model_file

    @classmethod
    def load(cls, file_path: str) -> "BaseRecommender":

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Đường dẫn '{path}' không tồn tại.")

        if path.is_dir():
            pkl_files = sorted(path.glob("*.pkl"))
            if not pkl_files:
                raise FileNotFoundError(f"Chưa lưu model pretrained nào '{path}'.")
            file_path = pkl_files[-1]
        else:
            file_path = path

        with open(file_path, "rb") as f:
            model = pickle.load(f)

        model.load_from = file_path.stem

        return model
