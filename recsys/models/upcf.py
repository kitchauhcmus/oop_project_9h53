from numbers import Integral, Real
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from recsys.exceptions import DataError, InvalidParameterError
from recsys.models.base_sequential import BaseNextBasketRecommender, _train_histories


class UPCF(BaseNextBasketRecommender):
    """Mô hình User-wise Popularity + Collaborative Filtering (UP-CF@r) cho gợi ý giỏ hàng kế tiếp."""

    def __init__(
        self,
        recency: int = 1,
        locality: float = 1.0,
        asymmetry: float = 0.25,
        popularity_weight: float = 0.5,
        k_neighbors: int | None = None,
        name: str = "UPCF",
        verbose: bool = False,
    ) -> None:
        super().__init__(name=name, verbose=verbose)
        self._validate_params(recency, locality, asymmetry, popularity_weight, k_neighbors)

        self._recency: int = int(recency)
        self._locality: float = float(locality)
        self._asymmetry: float = float(asymmetry)
        self._popularity_weight: float = float(popularity_weight)
        self._k_neighbors: int | None = None if k_neighbors is None else int(k_neighbors)

        self._U: csr_matrix | None = None
        self._U_T: csr_matrix | None = None
        self._row_norms: np.ndarray = np.array([], dtype=np.float64)
        self._pop: np.ndarray = np.array([], dtype=np.float32)

    @staticmethod
    def _validate_params(
        recency: Any,
        locality: Any,
        asymmetry: Any,
        popularity_weight: Any,
        k_neighbors: Any,
    ) -> None:
        if isinstance(recency, (bool, np.bool_)) or not isinstance(recency, Integral) or recency <= 0:
            raise InvalidParameterError("recency phải là số nguyên dương.")
        if (
            isinstance(locality, (bool, np.bool_))
            or not isinstance(locality, Real)
            or not np.isfinite(locality)
            or locality <= 0
        ):
            raise InvalidParameterError("locality phải là số thực hữu hạn dương.")
        if (
            isinstance(asymmetry, (bool, np.bool_))
            or not isinstance(asymmetry, Real)
            or not np.isfinite(asymmetry)
            or not (0.0 <= asymmetry <= 1.0)
        ):
            raise InvalidParameterError("asymmetry phải nằm trong đoạn [0, 1].")
        if (
            isinstance(popularity_weight, (bool, np.bool_))
            or not isinstance(popularity_weight, Real)
            or not np.isfinite(popularity_weight)
            or not (0.0 <= popularity_weight <= 1.0)
        ):
            raise InvalidParameterError("popularity_weight phải nằm trong đoạn [0, 1].")
        if k_neighbors is not None and (
            isinstance(k_neighbors, (bool, np.bool_))
            or not isinstance(k_neighbors, Integral)
            or k_neighbors <= 0
        ):
            raise InvalidParameterError("k_neighbors phải là số nguyên dương hoặc None.")

    def _compute_up_counts(
        self,
        history_baskets: tuple[tuple[int, ...], ...],
        num_items: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        recent = [basket for basket in history_baskets if basket][-self._recency :]
        if not recent:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

        counts: dict[int, int] = {}
        for basket in recent:
            for iid in set(basket):
                if 0 <= iid < num_items:
                    counts[iid] = counts.get(iid, 0) + 1
        if not counts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

        denom = float(len(recent))
        cols = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
        vals = np.fromiter((c / denom for c in counts.values()), dtype=np.float64, count=len(counts))
        return cols, vals

    def _fit_internal(self, train_set: Any) -> None:
        n_users = int(train_set.num_users)
        n_items = int(train_set.num_items)
        if n_users <= 0 or n_items <= 0:
            raise DataError("Dataset phải có num_users và num_items dương.")

        histories = _train_histories(train_set)
        rows_idx: list[int] = []
        cols_idx: list[int] = []
        data_vals: list[float] = []
        pop_counts = np.zeros(n_items, dtype=np.float64)

        for u in range(n_users):
            hist = histories.get(u, ())
            for basket in hist:
                for iid in set(basket):
                    if 0 <= iid < n_items:
                        pop_counts[iid] += 1.0
            cols, vals = self._compute_up_counts(hist, n_items)
            if len(cols) > 0:
                rows_idx.extend([u] * len(cols))
                cols_idx.extend(cols.tolist())
                data_vals.extend(vals.tolist())

        U = csr_matrix(
            (np.asarray(data_vals, dtype=np.float64), (np.asarray(rows_idx, dtype=np.int32), np.asarray(cols_idx, dtype=np.int32))),
            shape=(n_users, n_items),
            dtype=np.float64,
        )
        U.sort_indices()
        if U.nnz == 0:
            raise DataError("UPCF không tìm thấy giỏ hàng hoặc tương tác hợp lệ trong tập huấn luyện.")

        self._U = U
        self._U_T = U.T.tocsr()
        self._row_norms = np.sqrt(np.asarray(U.multiply(U).sum(axis=1)).ravel()).astype(np.float64)
        max_pop = float(np.max(pop_counts)) if pop_counts.size > 0 else 0.0
        self._pop = (pop_counts / max_pop if max_pop > 0.0 else pop_counts).astype(np.float32)

    def _score_basket(
        self,
        user_idx: int | None,
        history_baskets: tuple[tuple[int, ...], ...],
    ) -> np.ndarray:
        n_users, n_items = self._U.shape
        q_cols, q_vals = self._compute_up_counts(history_baskets, n_items)

        up_dense = np.zeros(n_items, dtype=np.float64)
        if len(q_cols) > 0:
            up_dense[q_cols] = q_vals

        q_norm = float(np.linalg.norm(q_vals))
        if q_norm > 0.0:
            dots = (self._U[:, q_cols] @ q_vals).ravel()
            a = self._asymmetry
            denom = (q_norm ** (2.0 * a)) * (self._row_norms ** (2.0 * (1.0 - a)))
            sim = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
            if user_idx is not None and 0 <= user_idx < n_users:
                sim[user_idx] = 0.0
            sim = np.power(np.maximum(sim, 0.0), self._locality)

            if self._k_neighbors is not None and self._k_neighbors < n_users:
                top_k = np.argpartition(sim, -self._k_neighbors)[-self._k_neighbors :]
                top_sims = sim[top_k]
                nz_mask = top_sims > 0.0
                if np.any(nz_mask):
                    active_u = top_k[nz_mask]
                    cf = np.asarray(top_sims[nz_mask] @ self._U[active_u], dtype=np.float64).ravel()
                else:
                    cf = np.zeros(n_items, dtype=np.float64)
            else:
                nz_u = np.flatnonzero(sim > 0.0)
                if len(nz_u) > 0:
                    cf = np.asarray(sim[nz_u] @ self._U[nz_u], dtype=np.float64).ravel()
                else:
                    cf = np.zeros(n_items, dtype=np.float64)

            cf_max = float(np.max(cf)) if cf.size > 0 else 0.0
            if cf_max > 0.0:
                cf /= cf_max
        else:
            cf = np.zeros(n_items, dtype=np.float64)

        w = self._popularity_weight
        scores = w * up_dense + (1.0 - w) * cf + 1e-6 * self._pop
        return scores.astype(np.float32)

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "UPCF":
        """Cập nhật trực tuyến hồ sơ tần suất người dùng (U) và độ phổ biến (pop) cho (user, item) đã biết."""
        self._check_fitted()
        self._validate_partial_fit_rating(rating)
        u = self._to_inner_uid(raw_uid)
        i = self._to_inner_iid(raw_iid)

        U_lil = self._U.tolil()
        current_val = float(U_lil[u, i])
        step = 1.0 / float(self._recency)
        U_lil[u, i] = min(1.0, current_val + step)
        U_csr = U_lil.tocsr()
        U_csr.sort_indices()

        self._U = U_csr
        self._U_T = U_csr.T.tocsr()
        row = U_csr.getrow(u)
        self._row_norms[u] = float(np.sqrt(row.multiply(row).sum()))

        pop = self._pop.astype(np.float64)
        pop[i] += 0.1
        max_pop = float(np.max(pop))
        if max_pop > 0.0:
            pop /= max_pop
        self._pop = pop.astype(np.float32)
        return self
