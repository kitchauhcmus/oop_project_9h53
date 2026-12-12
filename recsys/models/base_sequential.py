from abc import abstractmethod
from collections import defaultdict
from numbers import Integral
from typing import Any, List, Tuple

import numpy as np

from recsys.exceptions import InvalidParameterError, UnknownEntityError
from recsys.models.base import BaseRecommender


def _train_histories(train_set: Any) -> dict[int, tuple[tuple[int, ...], ...]]:
    """Trích xuất lịch sử giỏ hàng theo từng user từ train_set."""
    baskets = getattr(train_set, "baskets", None)
    if isinstance(baskets, dict):
        return {
            int(u): tuple(
                tuple(int(i) for i in basket)
                for basket in history
            )
            for u, history in baskets.items()
        }

    u_indices, i_indices, _ = BaseRecommender._extract_triplets(train_set)
    grouped: dict[int, list[int]] = defaultdict(list)
    for u, i in zip(u_indices.tolist(), i_indices.tolist()):
        grouped[int(u)].append(int(i))
    return {u: (tuple(items),) for u, items in grouped.items()}


def _clean_item_sequence(items: Any, num_items: int) -> tuple[int, ...]:
    if items is None:
        return ()
    cleaned: list[int] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            continue
        idx = int(item)
        if 0 <= idx < num_items:
            cleaned.append(idx)
    return tuple(cleaned)


def _clean_basket_history(history_baskets: Any, num_items: int) -> tuple[tuple[int, ...], ...]:
    if history_baskets is None:
        return ()
    cleaned_baskets: list[tuple[int, ...]] = []
    for basket in history_baskets:
        cleaned = _clean_item_sequence(basket, num_items)
        if cleaned:
            cleaned_baskets.append(cleaned)
    return tuple(cleaned_baskets)


class BaseNextBasketRecommender(BaseRecommender):
    """Lớp cơ sở cho các mô hình gợi ý giỏ hàng kế tiếp (Next-Basket)."""

    @abstractmethod
    def _score_basket(
        self,
        user_idx: int | None,
        history_baskets: tuple[tuple[int, ...], ...],
    ) -> np.ndarray:
        pass

    def rank_basket(
        self,
        user_idx: int | None,
        item_indices: List[int] | np.ndarray | None,
        history_baskets: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        if user_idx is None:
            inner_uid = None
        elif isinstance(user_idx, (bool, np.bool_)) or not isinstance(user_idx, (int, np.integer)) or user_idx < 0:
            raise UnknownEntityError(f"user_idx={user_idx} nằm ngoài phạm vi.")
        elif int(user_idx) < self._train_set.num_users:
            inner_uid = int(user_idx)
        else:
            # Held-out test users in user-level NextBasketEvaluation are unseen during fit
            # and scored from their observed history_baskets.
            inner_uid = None
        candidates = self._validate_item_indices(item_indices)
        cleaned_history = _clean_basket_history(history_baskets, self._train_set.num_items)
        all_scores = np.asarray(self._score_basket(inner_uid, cleaned_history), dtype=np.float32).copy()
        return self._rank_candidates(all_scores, candidates)

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        baskets = getattr(self._train_set, "baskets", None)
        if isinstance(baskets, dict):
            history = _clean_basket_history(baskets.get(inner_uid, ()), self._train_set.num_items)
        else:
            seen = sorted(self._get_seen_items(inner_uid))
            history = (tuple(seen),) if seen else ()
        return np.asarray(self._score_basket(inner_uid, history), dtype=np.float32)


class BaseNextItemRecommender(BaseRecommender):
    """Lớp cơ sở cho các mô hình gợi ý item kế tiếp theo chuỗi (Next-Item)."""

    @abstractmethod
    def _score_next_item(
        self,
        user_idx: int | None,
        item_history: tuple[int, ...],
    ) -> np.ndarray:
        pass

    def rank_next_item(
        self,
        user_idx: int | None,
        item_indices: List[int] | np.ndarray | None,
        item_history: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        inner_uid = self._validate_user_idx(user_idx, allow_none=True)
        candidates = self._validate_item_indices(item_indices)
        cleaned_history = _clean_item_sequence(item_history, self._train_set.num_items)
        all_scores = np.asarray(self._score_next_item(inner_uid, cleaned_history), dtype=np.float32).copy()
        return self._rank_candidates(all_scores, candidates)

    def recommend_next_item(
        self,
        recent_items: Any,
        top_k: int = 10,
        raw_uid: str | None = None,
        remove_seen: bool = False,
    ) -> List[Tuple[str, float]]:
        self._check_fitted()
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or top_k <= 0:
            raise InvalidParameterError(f"Tham số top_k phải là số nguyên dương, nhận được: {top_k}")
        if not isinstance(remove_seen, (bool, np.bool_)):
            raise InvalidParameterError("remove_seen must be a boolean.")

        inner_uid = None if raw_uid is None else self._to_inner_uid(raw_uid)
        inner_recent: list[int] = []
        if recent_items is not None:
            for raw_iid in recent_items:
                try:
                    inner_recent.append(self._to_inner_iid(raw_iid))
                except UnknownEntityError:
                    continue

        scores = np.asarray(self._score_next_item(inner_uid, tuple(inner_recent)), dtype=np.float32).copy()
        for iid in inner_recent:
            scores[iid] = -np.inf
        if remove_seen and inner_uid is not None:
            for seen_iid in self._get_seen_items(inner_uid):
                scores[seen_iid] = -np.inf

        k = min(int(top_k), self._train_set.num_items)
        top_indices = self._top_k_indices(scores, k)
        results: list[tuple[str, float]] = []
        for idx in top_indices:
            if scores[idx] == -np.inf:
                break
            results.append((self._to_raw_iid(int(idx)), float(scores[idx])))
        return results


class BaseWithinBasketRecommender(BaseRecommender):
    """Lớp cơ sở cho các mô hình gợi ý hoàn thiện giỏ hàng hiện tại (Within-Basket)."""

    @abstractmethod
    def _score_within_basket(
        self,
        user_idx: int | None,
        current_basket: tuple[int, ...],
        history_baskets: tuple[tuple[int, ...], ...] | None,
    ) -> np.ndarray:
        pass

    def rank_within_basket(
        self,
        user_idx: int | None,
        item_indices: List[int] | np.ndarray | None,
        current_basket: Any,
        history_baskets: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        inner_uid = self._validate_user_idx(user_idx, allow_none=True)
        candidates = self._validate_item_indices(item_indices)
        cleaned_basket = _clean_item_sequence(current_basket, self._train_set.num_items)
        cleaned_history = (
            None
            if history_baskets is None
            else _clean_basket_history(history_baskets, self._train_set.num_items)
        )
        all_scores = np.asarray(
            self._score_within_basket(inner_uid, cleaned_basket, cleaned_history),
            dtype=np.float32,
        ).copy()
        for iid in cleaned_basket:
            all_scores[iid] = -np.inf
        return self._rank_candidates(all_scores, candidates)

    def recommend_within_basket(
        self,
        current_basket: Any,
        top_k: int = 10,
        raw_uid: str | None = None,
    ) -> List[Tuple[str, float]]:
        self._check_fitted()
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or top_k <= 0:
            raise InvalidParameterError(f"Tham số top_k phải là số nguyên dương, nhận được: {top_k}")

        inner_uid = None if raw_uid is None else self._to_inner_uid(raw_uid)
        inner_basket: list[int] = []
        if current_basket is not None:
            for raw_iid in current_basket:
                try:
                    inner_basket.append(self._to_inner_iid(raw_iid))
                except UnknownEntityError:
                    continue

        scores = np.asarray(
            self._score_within_basket(inner_uid, tuple(inner_basket), None),
            dtype=np.float32,
        ).copy()
        for iid in inner_basket:
            scores[iid] = -np.inf

        k = min(int(top_k), self._train_set.num_items)
        top_indices = self._top_k_indices(scores, k)
        results: list[tuple[str, float]] = []
        for idx in top_indices:
            if scores[idx] == -np.inf:
                break
            results.append((self._to_raw_iid(int(idx)), float(scores[idx])))
        return results
