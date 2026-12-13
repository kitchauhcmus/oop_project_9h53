import warnings
from numbers import Integral, Real
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from recsys.exceptions import DataError, InvalidParameterError
from recsys.models.base import BaseRecommender
from recsys.models.early_stopping import EarlyStopping


class NMF(BaseRecommender):
    """Mô hình Phân rã Ma trận Không âm (Non-negative Matrix Factorization)."""

    _EPS: float = 1e-8

    def __init__(
        self,
        k_factors: int = 15,
        n_epochs: int = 50,
        reg: float = 0.02,
        random_state: int | None = 42,
        name: str = "NMF",
        verbose: bool = False,
        early_stopping: bool = False,
        patience: int = 3,
        min_delta: float = 0.0,
        use_bias: bool = False,
        bias_reg: float = 10.0,
    ) -> None:
        super().__init__(name=name, verbose=verbose)
        self._validate_params(k_factors, n_epochs, reg, random_state, use_bias, bias_reg)
        self._validate_early_stopping(early_stopping, patience, min_delta)

        self._k: int = int(k_factors)
        self._n_epochs: int = int(n_epochs)
        self._reg: float = float(reg)
        self._random_state: int | None = None if random_state is None else int(random_state)
        self._early_stopping: bool = bool(early_stopping)
        self._patience: int = int(patience)
        self._min_delta: float = float(min_delta)
        self._use_bias: bool = bool(use_bias)
        self._bias_reg: float = float(bias_reg)

        self._P: np.ndarray = np.array([], dtype=np.float32)
        self._Q: np.ndarray = np.array([], dtype=np.float32)
        self._mu: float = 0.0
        self._u_bias: np.ndarray = np.array([], dtype=np.float32)
        self._i_bias: np.ndarray = np.array([], dtype=np.float32)
        self._best_epoch: int | None = None
        self._epochs_run: int = 0

    @staticmethod
    def _validate_params(
        k_factors: int,
        n_epochs: int,
        reg: float,
        random_state: int | None,
        use_bias: Any = False,
        bias_reg: Any = 10.0,
    ) -> None:
        if isinstance(k_factors, (bool, np.bool_)) or not isinstance(k_factors, Integral) or k_factors <= 0:
            raise InvalidParameterError("k_factors phải là số nguyên dương.")
        if isinstance(n_epochs, (bool, np.bool_)) or not isinstance(n_epochs, Integral) or n_epochs <= 0:
            raise InvalidParameterError("n_epochs phải là số nguyên dương.")
        if isinstance(reg, (bool, np.bool_)) or not isinstance(reg, Real) or not np.isfinite(reg) or reg < 0:
            raise InvalidParameterError("Hệ số điều chuẩn (reg) phải là số thực hữu hạn không âm.")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, Integral)
        ):
            raise InvalidParameterError("random_state phải là số nguyên hoặc None.")
        if not isinstance(use_bias, (bool, np.bool_)):
            raise InvalidParameterError("use_bias phải là kiểu boolean.")
        if (
            isinstance(bias_reg, (bool, np.bool_))
            or not isinstance(bias_reg, Real)
            or not np.isfinite(bias_reg)
            or bias_reg < 0
        ):
            raise InvalidParameterError("bias_reg phải là số thực hữu hạn không âm.")

    @classmethod
    def _prepare_triplets(cls, train_set: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        try:
            u_raw, i_raw, r_raw = cls._extract_triplets(train_set)
        except (AttributeError, TypeError, ValueError) as error:
            raise DataError("Dataset không hợp lệ hoặc không thể trích xuất bộ ba (u, i, r).") from error

        u_arr = np.asarray(u_raw)
        i_arr = np.asarray(i_raw)
        r_arr = np.asarray(r_raw)

        if (
            u_arr.ndim != 1
            or i_arr.ndim != 1
            or r_arr.ndim != 1
            or len(u_arr) == 0
            or not (len(u_arr) == len(i_arr) == len(r_arr))
        ):
            raise DataError("Dữ liệu tương tác (u, i, r) phải là các mảng một chiều khác rỗng cùng độ dài.")

        if u_arr.dtype.kind not in {"i", "u"} or i_arr.dtype.kind not in {"i", "u"}:
            raise DataError("Chỉ số user và item phải là kiểu số nguyên.")
        if r_arr.dtype.kind == "b":
            raise DataError("Giá trị rating không được là kiểu boolean.")

        try:
            ratings = np.asarray(r_arr, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise DataError("Giá trị rating trong tập huấn luyện phải là kiểu số.") from error

        if not np.isfinite(ratings).all():
            raise DataError("Mọi giá trị rating trong tập huấn luyện phải hữu hạn.")
        if np.any(ratings < 0):
            raise DataError("NMF yêu cầu mọi giá trị rating trong tập huấn luyện không âm (>= 0).")

        raw_n_users = getattr(train_set, "num_users", None)
        raw_n_items = getattr(train_set, "num_items", None)
        if (
            isinstance(raw_n_users, (bool, np.bool_))
            or isinstance(raw_n_items, (bool, np.bool_))
            or not isinstance(raw_n_users, Integral)
            or not isinstance(raw_n_items, Integral)
        ):
            raise DataError("Dataset thiếu thông tin num_users hoặc num_items nguyên hợp lệ.")
        n_users = int(raw_n_users)
        n_items = int(raw_n_items)
        if n_users <= 0 or n_items <= 0:
            raise DataError("num_users và num_items phải lớn hơn 0.")

        u_int64 = u_arr.astype(np.int64)
        i_int64 = i_arr.astype(np.int64)
        if np.any(u_int64 < 0) or np.any(u_int64 >= n_users) or np.any(i_int64 < 0) or np.any(i_int64 >= n_items):
            raise DataError("Chỉ số user/item vượt ngoài phạm vi num_users hoặc num_items.")

        # Khử trùng lặp theo quy tắc giữ dòng xuất hiện đầu tiên (keep-first) như Dataset.build()
        flat_keys = u_int64 * n_items + i_int64
        _, first_idx = np.unique(flat_keys, return_index=True)
        if len(first_idx) < len(flat_keys):
            first_idx.sort()
            u_int64 = u_int64[first_idx]
            i_int64 = i_int64[first_idx]
            ratings = ratings[first_idx]

        return u_int64.astype(np.int32), i_int64.astype(np.int32), ratings, n_users, n_items

    def _fit_internal(self, train_set: Any) -> None:
        u_indices, i_indices, ratings, n_users, n_items = self._prepare_triplets(train_set)

        rng = np.random.default_rng(self._random_state)
        mean_rating = float(np.mean(ratings, dtype=np.float64))
        scale = np.sqrt(max(mean_rating, 0.01) / self._k)

        P = rng.uniform(0.01, 1.0, size=(n_users, self._k)) * scale
        Q = rng.uniform(0.01, 1.0, size=(n_items, self._k)) * scale

        R_csr = csr_matrix(
            (ratings, (u_indices, i_indices)),
            shape=(n_users, n_items),
            dtype=np.float64,
        )
        R_csr.sort_indices()
        R_hat = R_csr.copy()

        csr_u = np.repeat(np.arange(n_users, dtype=np.int32), np.diff(R_csr.indptr))
        csr_i = R_csr.indices

        reg = self._reg
        eps = self._EPS
        use_bias = self._use_bias
        bias_reg = self._bias_reg

        mu = float(np.mean(R_csr.data, dtype=np.float64)) if use_bias else 0.0
        bu = np.zeros(n_users, dtype=np.float64)
        bi = np.zeros(n_items, dtype=np.float64)
        if use_bias:
            u_deg = np.bincount(csr_u, minlength=n_users).astype(np.float64)
            i_deg = np.bincount(csr_i, minlength=n_items).astype(np.float64)
            target_csr = R_csr.copy()
        else:
            u_deg = np.array([], dtype=np.float64)
            i_deg = np.array([], dtype=np.float64)
            target_csr = R_csr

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

        with np.errstate(over="ignore", invalid="ignore"):
            for epoch_idx in range(self._n_epochs):
                if use_bias:
                    pq = np.einsum("ij,ij->i", P[csr_u], Q[csr_i])
                    res_u = R_csr.data - mu - bi[csr_i] - pq
                    bu = np.bincount(csr_u, weights=res_u, minlength=n_users) / np.maximum(
                        bias_reg + u_deg, eps
                    )
                    res_i = R_csr.data - mu - bu[csr_u] - pq
                    bi = np.bincount(csr_i, weights=res_i, minlength=n_items) / np.maximum(
                        bias_reg + i_deg, eps
                    )
                    target_csr.data[:] = np.maximum(R_csr.data - mu - bu[csr_u] - bi[csr_i], 0.0)

                R_hat.data[:] = np.einsum("ij,ij->i", P[csr_u], Q[csr_i])
                P *= (target_csr @ Q) / ((R_hat @ Q) + reg * P + eps)

                R_hat.data[:] = np.einsum("ij,ij->i", P[csr_u], Q[csr_i])
                Q *= (target_csr.T @ P) / ((R_hat.T @ P) + reg * Q + eps)

                self._epochs_run = epoch_idx + 1
                if stopper is not None:
                    val_u, val_i, val_r = val_triplets
                    val_pred = np.einsum("ij,ij->i", P[val_u], Q[val_i])
                    if use_bias:
                        val_pred = val_pred + mu + bu[val_u] + bi[val_i]
                    val_rmse = float(np.sqrt(np.mean((val_r - val_pred) ** 2)))
                    if self._verbose:
                        print(f"[{self._name}] epoch={self._epochs_run} val_rmse={val_rmse:.6f}")
                    should_stop = stopper.update(
                        val_rmse,
                        self._epochs_run,
                        lambda: {"P": P, "Q": Q, "bu": bu, "bi": bi},
                    )
                    if should_stop:
                        break
                elif self._verbose:
                    print(f"[{self._name}] epoch={self._epochs_run}/{self._n_epochs}")

            if stopper is not None and stopper.best_state is not None:
                P = stopper.best_state["P"]
                Q = stopper.best_state["Q"]
                bu = stopper.best_state["bu"]
                bi = stopper.best_state["bi"]
                self._best_epoch = stopper.best_epoch

            P_f32 = P.astype(np.float32)
            Q_f32 = Q.astype(np.float32)
            bu_f32 = bu.astype(np.float32)
            bi_f32 = bi.astype(np.float32)

        if not (
            np.isfinite(P_f32).all()
            and np.isfinite(Q_f32).all()
            and np.isfinite(bu_f32).all()
            and np.isfinite(bi_f32).all()
        ):
            raise DataError("Trọng số mô hình NMF bị tràn số (NaN/Inf) sau khi huấn luyện.")

        self._P = P_f32
        self._Q = Q_f32
        self._mu = float(mu)
        self._u_bias = bu_f32
        self._i_bias = bi_f32

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        scores = np.dot(self._Q, self._P[inner_uid])
        if getattr(self, "_use_bias", False):
            scores = scores + float(getattr(self, "_mu", 0.0)) + self._u_bias[inner_uid] + self._i_bias
        return scores.astype(np.float32)

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "NMF":
        """Cập nhật trực tuyến một bước chiếu không âm cho cặp (user, item) đã biết."""
        self._check_fitted()
        val = self._validate_partial_fit_rating(rating)
        if val < 0.0:
            raise InvalidParameterError("NMF yêu cầu rating không âm (>= 0) khi gọi partial_fit().")
        u = self._to_inner_uid(raw_uid)
        i = self._to_inner_iid(raw_iid)

        pu = self._P[u].astype(np.float64)
        qi = self._Q[i].astype(np.float64)
        pred = float(np.dot(pu, qi))
        if self._use_bias:
            pred += float(self._mu) + float(self._u_bias[u]) + float(self._i_bias[i])

        err = val - pred
        lr = 0.05
        reg = self._reg
        if self._use_bias:
            self._u_bias[u] = np.float32(float(self._u_bias[u]) + lr * (err - reg * float(self._u_bias[u])))
            self._i_bias[i] = np.float32(float(self._i_bias[i]) + lr * (err - reg * float(self._i_bias[i])))

        new_pu = np.maximum(pu + lr * (err * qi - reg * pu), self._EPS)
        new_qi = np.maximum(qi + lr * (err * pu - reg * qi), self._EPS)
        self._P[u] = new_pu.astype(np.float32)
        self._Q[i] = new_qi.astype(np.float32)
        return self
