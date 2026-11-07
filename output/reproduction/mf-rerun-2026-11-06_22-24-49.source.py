import numpy as np
from numbers import Integral, Real
from typing import Any
from recsys.models.base import BaseRecommender
from recsys.exceptions import InvalidParameterError

class MatrixFactorization(BaseRecommender):
    """Mô hình Phân rã Ma trận huấn luyện bằng SGD"""
    def __init__(
        self,
        k_factors: int = 20,
        learning_rate: float = 0.01,
        reg: float = 0.02,
        n_epochs: int = 15,
        use_bias: bool = True,
        random_state: int = 42,
        name: str = "MatrixFactorization"
    ):
        super().__init__(name=name)
        self._validate_params(k_factors, learning_rate, reg, n_epochs)

        self._k = k_factors
        self._lr = learning_rate
        self._reg = reg
        self._n_epochs = n_epochs
        self._use_bias = use_bias
        self._random_state = random_state

        self._global_mean: float = 0.0
        self._u_bias: np.ndarray = np.array([])
        self._i_bias: np.ndarray = np.array([])
        self._P: np.ndarray = np.array([])
        self._Q: np.ndarray = np.array([])

    @staticmethod
    def _validate_params(k_factors: int, lr: float, reg: float, n_epochs: int) -> None:
        if not isinstance(k_factors, Integral) or isinstance(k_factors, (bool, np.bool_)) or k_factors <= 0:
            raise InvalidParameterError("k_factors phải là số nguyên dương.")
        if not isinstance(lr, Real) or isinstance(lr, (bool, np.bool_)) or not np.isfinite(lr) or lr <= 0:
            raise InvalidParameterError("learning_rate phải lớn hơn 0.")
        if not isinstance(reg, Real) or isinstance(reg, (bool, np.bool_)) or not np.isfinite(reg) or reg < 0:
            raise InvalidParameterError("Hệ số điều chuẩn (reg) không được âm.")
        if not isinstance(n_epochs, Integral) or isinstance(n_epochs, (bool, np.bool_)) or n_epochs <= 0:
            raise InvalidParameterError("n_epochs phải là số nguyên dương.")

    def _fit_internal(self, train_set: Any) -> None:
        rng = np.random.default_rng(self._random_state)
        n_users, n_items = train_set.num_users, train_set.num_items
        u_indices, i_indices, ratings = self._extract_triplets(train_set)

        self._P = rng.normal(0.0, 0.1, size=(n_users, self._k)).astype(np.float32)
        self._Q = rng.normal(0.0, 0.1, size=(n_items, self._k)).astype(np.float32)
        self._u_bias = np.zeros(n_users, dtype=np.float32)
        self._i_bias = np.zeros(n_items, dtype=np.float32)
        self._global_mean = self._get_global_mean(train_set, ratings) if self._use_bias else 0.0

        n_interactions = len(ratings)
        order = np.arange(n_interactions)

        P, Q = self._P, self._Q
        u_b, i_b = self._u_bias, self._i_bias
        mu, lr, reg, use_bias = self._global_mean, self._lr, self._reg, self._use_bias

        for _ in range(self._n_epochs):
            rng.shuffle(order)
            for idx in order:
                u = u_indices[idx]
                i = i_indices[idx]
                r = ratings[idx]

                pu = P[u].copy()
                qi = Q[i].copy()
                pred = mu + u_b[u] + i_b[i] + np.dot(pu, qi)
                err = r - pred

                if use_bias:
                    u_b[u] += lr * (err - reg * u_b[u])
                    i_b[i] += lr * (err - reg * i_b[i])

                P[u] = pu + lr * (err * qi - reg * pu)
                Q[i] = qi + lr * (err * pu - reg * qi)

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        scores = np.dot(self._Q, self._P[inner_uid])
        if self._use_bias:
            scores = scores + self._global_mean + self._u_bias[inner_uid] + self._i_bias
        return scores
