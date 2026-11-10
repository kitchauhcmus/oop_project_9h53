from abc import ABC, abstractmethod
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
    def __init__(self, name: str, verbose=False):
        self._name = name
        self._is_fitted: bool = False
        self._train_set: Any = None
        self._verbose = verbose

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
        self._fit_internal(train_set)
        self._is_fitted = True
        return self

    @abstractmethod
    def _fit_internal(self, train_set: Any) -> None:
        pass

    @abstractmethod
    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        pass

    def score(self, user_idx: int, item_idx: int | None = None) -> np.ndarray | float:
        self._check_fitted()
        if isinstance(user_idx, (bool, np.bool_)) or not isinstance(user_idx, (int, np.integer)) or user_idx < 0 or user_idx >= self._train_set.num_users:
            raise UnknownEntityError(f"user_idx={user_idx} nằm ngoài phạm vi.")
        all_scores = self._score_all_items(int(user_idx))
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
        if item_indices is None:
            ranked_items = np.argsort(all_scores)[::-1]
            return ranked_items, all_scores
        sub_indices = np.asarray(item_indices, dtype=np.int32)
        sub_scores = all_scores[sub_indices]
        ranked_order = np.argsort(sub_scores)[::-1]
        return sub_indices[ranked_order], sub_scores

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
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            if scores[idx] == -np.inf:
                break
            results.append((self._to_raw_iid(int(idx)), float(scores[idx])))
        return results

    def save(self, save_dir=None) -> str:
        if save_dir is None:
            save_dir = get_cache_dir() / "model_weights"
        import os
        from datetime import datetime
        import pickle
        import copy

        model_dir = os.path.join(save_dir, self.name)
        os.makedirs(model_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        model_file = os.path.join(model_dir, "{}.pkl".format(timestamp))

        saved_model = copy.deepcopy(self)
        with open(model_file, "wb") as output:
            pickle.dump(saved_model, output, protocol=pickle.HIGHEST_PROTOCOL)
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
