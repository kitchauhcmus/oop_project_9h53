from numbers import Integral
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, diags

from recsys.exceptions import DataError, InvalidParameterError
from recsys.models.base_sequential import BaseWithinBasketRecommender


class BasketItemKNN(BaseWithinBasketRecommender):
    """Mô hình ItemKNN dựa trên đồng xuất hiện giỏ hàng (Within-Basket / Cart Completion)."""

    def __init__(
        self,
        k_neighbors: int | None = None,
        name: str = "BasketItemKNN",
        verbose: bool = False,
    ) -> None:
        super().__init__(name=name, verbose=verbose)
        if k_neighbors is not None and (
            isinstance(k_neighbors, (bool, np.bool_))
            or not isinstance(k_neighbors, Integral)
            or k_neighbors <= 0
        ):
            raise InvalidParameterError("k_neighbors phải là số nguyên dương hoặc None.")

        self._k_neighbors: int | None = None if k_neighbors is None else int(k_neighbors)
        self._S: csr_matrix | None = None
        self._pop: np.ndarray = np.array([], dtype=np.float32)

    @staticmethod
    def _prune_top_k_rows(S: csr_matrix, k: int) -> csr_matrix:
        n_rows, n_cols = S.shape
        rows_idx: list[int] = []
        cols_idx: list[int] = []
        vals: list[float] = []
        for r in range(n_rows):
            start, end = S.indptr[r], S.indptr[r + 1]
            if start == end:
                continue
            row_cols = S.indices[start:end]
            row_vals = S.data[start:end]
            if len(row_vals) > k:
                top_pos = np.argpartition(row_vals, -k)[-k:]
                row_cols = row_cols[top_pos]
                row_vals = row_vals[top_pos]
            rows_idx.extend([r] * len(row_cols))
            cols_idx.extend(row_cols.tolist())
            vals.extend(row_vals.tolist())
        pruned = csr_matrix(
            (
                np.asarray(vals, dtype=S.dtype),
                (np.asarray(rows_idx, dtype=np.int32), np.asarray(cols_idx, dtype=np.int32)),
            ),
            shape=(n_rows, n_cols),
            dtype=S.dtype,
        )
        pruned.sort_indices()
        return pruned

    def _fit_internal(self, train_set: Any) -> None:
        n_users = int(train_set.num_users)
        n_items = int(train_set.num_items)
        if n_users <= 0 or n_items <= 0:
            raise DataError("Dataset phải có num_users và num_items dương.")

        baskets = getattr(train_set, "baskets", None)
        rows_idx: list[int] = []
        cols_idx: list[int] = []

        if isinstance(baskets, dict) and len(baskets) > 0:
            row_id = 0
            for user_baskets in baskets.values():
                for basket in user_baskets:
                    unique_items = [iid for iid in dict.fromkeys(int(i) for i in basket) if 0 <= iid < n_items]
                    if unique_items:
                        rows_idx.extend([row_id] * len(unique_items))
                        cols_idx.extend(unique_items)
                        row_id += 1
            n_rows = row_id
        else:
            u_indices, i_indices, _ = self._extract_triplets(train_set)
            pairs = set(zip(u_indices.tolist(), i_indices.tolist()))
            for u_val, i_val in pairs:
                if 0 <= u_val < n_users and 0 <= i_val < n_items:
                    rows_idx.append(int(u_val))
                    cols_idx.append(int(i_val))
            n_rows = n_users

        if not rows_idx:
            raise DataError("BasketItemKNN không tìm thấy giỏ hàng hoặc tương tác hợp lệ trong tập huấn luyện.")

        M = csr_matrix(
            (
                np.ones(len(rows_idx), dtype=np.float64),
                (np.asarray(rows_idx, dtype=np.int32), np.asarray(cols_idx, dtype=np.int32)),
            ),
            shape=(n_rows, n_items),
            dtype=np.float64,
        )
        n = np.asarray(M.sum(axis=0)).ravel().astype(np.float64)
        inv_sqrt = np.where(n > 0.0, 1.0 / np.sqrt(np.where(n > 0.0, n, 1.0)), 0.0)
        Mn = (M @ diags(inv_sqrt, dtype=np.float64)).tocsr()
        S = (Mn.T @ Mn).tocsr()
        S.setdiag(0.0)
        S.eliminate_zeros()

        if self._k_neighbors is not None:
            S = self._prune_top_k_rows(S, self._k_neighbors)

        self._S = S.astype(np.float32)
        max_n = float(np.max(n)) if n.size > 0 else 0.0
        self._pop = (n / max_n if max_n > 0.0 else n).astype(np.float32)

    def _score_within_basket(
        self,
        user_idx: int | None,
        current_basket: tuple[int, ...],
        history_baskets: tuple[tuple[int, ...], ...] | None,
    ) -> np.ndarray:
        query = current_basket
        if not query and history_baskets:
            non_empty = [b for b in history_baskets if b]
            if non_empty:
                query = non_empty[-1]

        if query:
            q_idx = np.asarray(list(dict.fromkeys(query)), dtype=np.int32)
            sim_sum = np.asarray(self._S[q_idx].sum(axis=0), dtype=np.float64).ravel()
            scores = sim_sum + 1e-6 * self._pop
        else:
            scores = 1e-6 * self._pop
        return scores.astype(np.float32)

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        baskets = getattr(self._train_set, "baskets", None)
        query: tuple[int, ...] = ()
        if isinstance(baskets, dict) and inner_uid in baskets:
            non_empty = [b for b in baskets[inner_uid] if b]
            if non_empty:
                query = tuple(int(i) for i in non_empty[-1] if 0 <= int(i) < self._train_set.num_items)
        if not query:
            query = tuple(sorted(self._get_seen_items(inner_uid)))
        return self._score_within_basket(inner_uid, query, None)

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "BasketItemKNN":
        """Cập nhật trực tuyến độ phổ biến và liên kết đồng xuất hiện với giỏ gần nhất của user."""
        self._check_fitted()
        self._validate_partial_fit_rating(rating)
        u = self._to_inner_uid(raw_uid)
        i = self._to_inner_iid(raw_iid)

        pop = self._pop.astype(np.float64)
        pop[i] += 0.1
        max_pop = float(np.max(pop))
        if max_pop > 0.0:
            pop /= max_pop
        self._pop = pop.astype(np.float32)

        baskets = getattr(self._train_set, "baskets", None)
        co_items: list[int] = []
        if isinstance(baskets, dict) and u in baskets:
            non_empty = [b for b in baskets[u] if b]
            if non_empty:
                co_items = [int(x) for x in set(non_empty[-1]) if int(x) != i and 0 <= int(x) < self._train_set.num_items]
        if co_items and self._S is not None:
            S_lil = self._S.tolil()
            delta = 0.05
            for other in co_items:
                new_sim = min(1.0, float(S_lil[i, other]) + delta)
                S_lil[i, other] = new_sim
                S_lil[other, i] = new_sim
            S_csr = S_lil.tocsr()
            S_csr.setdiag(0.0)
            S_csr.eliminate_zeros()
            self._S = S_csr.astype(np.float32)
        return self
