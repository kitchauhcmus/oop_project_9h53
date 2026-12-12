import numpy as np
from typing import Any, List, Tuple
from recsys.models.base import BaseRecommender
from recsys.exceptions import InvalidParameterError

class PopularityRecommender(BaseRecommender):
    """Mô hình gợi ý theo độ phổ biến"""
    def __init__(self, name: str = "PopularityRecommender", verbose: bool = False):
        super().__init__(name=name, verbose=verbose)
        self._item_counts: np.ndarray = np.array([], dtype=np.float32)
        self._item_popularity_scores: np.ndarray = np.array([])

    def _fit_internal(self, train_set: Any) -> None:
        _, i_indices, _ = self._extract_triplets(train_set)
        counts = np.bincount(i_indices, minlength=train_set.num_items).astype(np.float32)
        max_count = float(np.max(counts)) if len(counts) > 0 else 1.0
        self._item_counts = counts
        self._item_popularity_scores = counts / max(max_count, 1.0)

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "PopularityRecommender":
        self._check_fitted()
        self._validate_partial_fit_rating(rating)
        inner_iid = self._to_inner_iid(raw_iid)
        if len(self._item_counts) != self._train_set.num_items:
            self._item_counts = self._item_popularity_scores.astype(np.float32, copy=True)
        self._item_counts[inner_iid] += 1.0
        max_count = float(np.max(self._item_counts)) if len(self._item_counts) > 0 else 1.0
        self._item_popularity_scores = self._item_counts / max(max_count, 1.0)
        return self

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        return self._item_popularity_scores

    def recommend_popular(self, top_k: int = 10) -> List[Tuple[str, float]]:
        self._check_fitted()
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise InvalidParameterError("Tham số top_k phải là số nguyên dương.")
        k = min(top_k, self._train_set.num_items)
        top_indices = self._top_k_indices(self._item_popularity_scores, k)
        return [
            (self._to_raw_iid(int(idx)), float(self._item_popularity_scores[idx]))
            for idx in top_indices
        ]