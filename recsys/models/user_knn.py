from numbers import Integral
import numpy as np
from scipy.sparse import csr_matrix, diags
from typing import Any
from recsys.models.base import BaseRecommender
from recsys.exceptions import InvalidParameterError

class UserKNNRecommender(BaseRecommender):
    """Mô hình Lọc cộng tác User-based KNN sử dụng độ đo Cosine Similarity."""
    def __init__(self, k_neighbors: int = 20, name: str = "UserKNNRecommender", verbose: bool = False):
        super().__init__(name=name, verbose=verbose)
        if isinstance(k_neighbors, (bool, np.bool_)) or not isinstance(k_neighbors, Integral) or k_neighbors <= 0:
            raise InvalidParameterError(f"k_neighbors phải là số nguyên dương, nhận được: {k_neighbors}")
        self._k_neighbors = int(k_neighbors)
        self._R: csr_matrix | None = None
        self._R_norm: csr_matrix | None = None
        self._R_norm_T: csr_matrix | None = None

    @property
    def k_neighbors(self) -> int:
        return self._k_neighbors

    def _fit_internal(self, train_set: Any) -> None:
        n_users, n_items = train_set.num_users, train_set.num_items
        u_indices, i_indices, ratings = self._extract_triplets(train_set)
        self._R = csr_matrix(
            (ratings.astype(np.float32, copy=False), (u_indices, i_indices)),
            shape=(n_users, n_items),
            dtype=np.float32,
        )

        norms = np.sqrt(np.asarray(self._R.multiply(self._R).sum(axis=1)).ravel())
        inv_norms = np.where(norms > 0.0, 1.0 / np.where(norms > 0.0, norms, 1.0), 0.0).astype(np.float32)
        self._R_norm = (diags(inv_norms, dtype=np.float32) @ self._R).tocsr()
        self._R_norm_T = self._R_norm.T.tocsr()

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        n_users, n_items = self._R.shape
        k = min(self._k_neighbors, n_users)
        if k == 0:
            return np.zeros(n_items, dtype=np.float32)

        user_sims = (self._R_norm[inner_uid] @ self._R_norm_T).toarray().ravel()
        user_sims[inner_uid] = 0.0

        if k < n_users:
            top_k_users = np.argpartition(user_sims, -k)[-k:]
        else:
            top_k_users = np.arange(n_users)
        top_k_sims = user_sims[top_k_users]

        sim_sum = float(np.sum(np.abs(top_k_sims))) + 1e-8
        scores = np.asarray(top_k_sims @ self._R[top_k_users], dtype=np.float32).ravel() / sim_sum
        return scores.astype(np.float32, copy=False)

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "UserKNNRecommender":
        self._check_fitted()
        value = self._validate_partial_fit_rating(rating)
        u = self._to_inner_uid(raw_uid)
        i = self._to_inner_iid(raw_iid)
        R_lil = self._R.tolil()
        R_lil[u, i] = np.float32(value)
        self._R = R_lil.tocsr()
        row = self._R.getrow(u)
        norm = float(np.sqrt(row.multiply(row).sum()))
        R_norm_lil = self._R_norm.tolil()
        R_norm_lil[u] = (row / norm) if norm > 0.0 else row
        self._R_norm = R_norm_lil.tocsr()
        self._R_norm_T = self._R_norm.T.tocsr()
        return self