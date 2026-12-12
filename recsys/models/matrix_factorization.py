import warnings
import numpy as np
from numbers import Integral, Real
from typing import Any
from recsys.models.base import BaseRecommender
from recsys.models.early_stopping import EarlyStopping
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
        random_state: int | None = 42,
        name: str = "MatrixFactorization",
        verbose: bool = False,
        batch_size: int | None = None,
        early_stopping: bool = False,
        patience: int = 3,
        min_delta: float = 0.0,
    ):
        super().__init__(name=name, verbose=verbose)
        self._validate_params(
            k_factors, learning_rate, reg, n_epochs, use_bias, random_state, batch_size
        )
        self._validate_early_stopping(early_stopping, patience, min_delta)

        self._k: int = int(k_factors)
        self._lr: float = float(learning_rate)
        self._reg: float = float(reg)
        self._n_epochs: int = int(n_epochs)
        self._use_bias: bool = bool(use_bias)
        self._random_state: int | None = None if random_state is None else int(random_state)
        self._batch_size: int | None = None if batch_size is None else int(batch_size)
        self._early_stopping: bool = bool(early_stopping)
        self._patience: int = int(patience)
        self._min_delta: float = float(min_delta)

        self._global_mean: float = 0.0
        self._u_bias: np.ndarray = np.array([])
        self._i_bias: np.ndarray = np.array([])
        self._P: np.ndarray = np.array([])
        self._Q: np.ndarray = np.array([])
        self._best_epoch: int | None = None
        self._epochs_run: int = 0

    @staticmethod
    def _validate_params(
        k_factors: int,
        lr: float,
        reg: float,
        n_epochs: int,
        use_bias: Any,
        random_state: Any,
        batch_size: Any,
    ) -> None:
        if not isinstance(k_factors, Integral) or isinstance(k_factors, (bool, np.bool_)) or k_factors <= 0:
            raise InvalidParameterError("k_factors phải là số nguyên dương.")
        if not isinstance(lr, Real) or isinstance(lr, (bool, np.bool_)) or not np.isfinite(lr) or lr <= 0:
            raise InvalidParameterError("learning_rate phải lớn hơn 0.")
        if not isinstance(reg, Real) or isinstance(reg, (bool, np.bool_)) or not np.isfinite(reg) or reg < 0:
            raise InvalidParameterError("Hệ số điều chuẩn (reg) không được âm.")
        if not isinstance(n_epochs, Integral) or isinstance(n_epochs, (bool, np.bool_)) or n_epochs <= 0:
            raise InvalidParameterError("n_epochs phải là số nguyên dương.")
        if not isinstance(use_bias, (bool, np.bool_)):
            raise InvalidParameterError("use_bias phải là kiểu boolean.")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, Integral)
        ):
            raise InvalidParameterError("random_state phải là số nguyên hoặc None.")
        if batch_size is not None and (
            isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size <= 0
        ):
            raise InvalidParameterError("batch_size phải là số nguyên dương hoặc None.")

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
        batch_size = self._batch_size

        val_triplets = self._validation_triplets() if self._early_stopping else None
        stopper = (
            EarlyStopping(patience=self._patience, min_delta=self._min_delta, higher_better=False)
            if val_triplets is not None
            else None
        )
        if self._early_stopping and stopper is None:
            warnings.warn(
                "early_stopping=True but no validation data; training all epochs",
                RuntimeWarning,
                stacklevel=2,
            )

        self._best_epoch = None
        self._epochs_run = 0

        for epoch_idx in range(self._n_epochs):
            rng.shuffle(order)
            if batch_size is None:
                for idx in order:
                    u = u_indices[idx]
                    i = i_indices[idx]
                    r = ratings[idx]

                    pu = P[u].copy()
                    qi = Q[i]
                    pred = mu + u_b[u] + i_b[i] + np.dot(pu, qi)
                    err = r - pred

                    if use_bias:
                        u_b[u] += lr * (err - reg * u_b[u])
                        i_b[i] += lr * (err - reg * i_b[i])

                    P[u] = pu + lr * (err * qi - reg * pu)
                    Q[i] = qi + lr * (err * pu - reg * qi)
            else:
                for start in range(0, n_interactions, batch_size):
                    batch_idx = order[start : start + batch_size]
                    u = u_indices[batch_idx]
                    i = i_indices[batch_idx]
                    r = ratings[batch_idx]

                    pu = P[u]
                    qi = Q[i]
                    pred = mu + np.einsum("ij,ij->i", pu, qi)
                    if use_bias:
                        pred = pred + u_b[u] + i_b[i]
                    err = r - pred

                    uc = np.bincount(u, minlength=n_users)[u]
                    ic = np.bincount(i, minlength=n_items)[i]
                    u_scale = lr / uc
                    i_scale = lr / ic

                    np.add.at(P, u, u_scale[:, None] * (err[:, None] * qi - reg * pu))
                    np.add.at(Q, i, i_scale[:, None] * (err[:, None] * pu - reg * qi))
                    if use_bias:
                        np.add.at(u_b, u, u_scale * (err - reg * u_b[u]))
                        np.add.at(i_b, i, i_scale * (err - reg * i_b[i]))

            self._epochs_run = epoch_idx + 1
            if stopper is not None:
                val_u, val_i, val_r = val_triplets
                val_pred = mu + u_b[val_u] + i_b[val_i] + np.einsum("ij,ij->i", P[val_u], Q[val_i])
                val_rmse = float(np.sqrt(np.mean((val_r - val_pred) ** 2)))
                if self._verbose:
                    print(f"[{self._name}] epoch={self._epochs_run} val_rmse={val_rmse:.6f}")
                should_stop = stopper.update(
                    val_rmse,
                    self._epochs_run,
                    lambda: {"P": P, "Q": Q, "bu": u_b, "bi": i_b},
                )
                if should_stop:
                    break
            elif self._verbose:
                print(f"[{self._name}] epoch={self._epochs_run}/{self._n_epochs}")

        if stopper is not None and stopper.best_state is not None:
            self._P = stopper.best_state["P"]
            self._Q = stopper.best_state["Q"]
            self._u_bias = stopper.best_state["bu"]
            self._i_bias = stopper.best_state["bi"]
            self._best_epoch = stopper.best_epoch

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        scores = np.dot(self._Q, self._P[inner_uid])
        if self._use_bias:
            scores = scores + self._global_mean + self._u_bias[inner_uid] + self._i_bias
        return scores

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "MatrixFactorization":
        self._check_fitted()
        value = self._validate_partial_fit_rating(rating)
        u = self._to_inner_uid(raw_uid)
        i = self._to_inner_iid(raw_iid)
        pu = self._P[u].astype(np.float64, copy=True)
        qi = self._Q[i].astype(np.float64, copy=True)
        pred = float(np.dot(pu, qi))
        if self._use_bias:
            pred += self._global_mean + float(self._u_bias[u]) + float(self._i_bias[i])
        err = value - pred
        lr, reg = self._lr, self._reg
        if self._use_bias:
            self._u_bias[u] = np.float32(float(self._u_bias[u]) + lr * (err - reg * float(self._u_bias[u])))
            self._i_bias[i] = np.float32(float(self._i_bias[i]) + lr * (err - reg * float(self._i_bias[i])))
        self._P[u] = (pu + lr * (err * qi - reg * pu)).astype(np.float32)
        self._Q[i] = (qi + lr * (err * pu - reg * qi)).astype(np.float32)
        return self
