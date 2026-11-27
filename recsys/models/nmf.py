from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from recsys.exceptions import DataError, InvalidParameterError
from recsys.models.base import BaseRecommender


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
    ) -> None:
        self._validate_name_and_verbose(name, verbose)
        super().__init__(name=name, verbose=bool(verbose))
        self._validate_params(k_factors, n_epochs, reg, random_state)

        self._k: int = int(k_factors)
        self._n_epochs: int = int(n_epochs)
        self._reg: float = float(reg)
        self._random_state: int | None = None if random_state is None else int(random_state)

        self._P: np.ndarray = np.array([], dtype=np.float32)
        self._Q: np.ndarray = np.array([], dtype=np.float32)

    @staticmethod
    def _validate_name_and_verbose(name: str, verbose: bool) -> None:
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
    def _validate_params(
        k_factors: int,
        n_epochs: int,
        reg: float,
        random_state: int | None,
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

        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(self._n_epochs):
                R_hat.data[:] = np.einsum("ij,ij->i", P[csr_u], Q[csr_i])
                P *= (R_csr @ Q) / ((R_hat @ Q) + reg * P + eps)

                R_hat.data[:] = np.einsum("ij,ij->i", P[csr_u], Q[csr_i])
                Q *= (R_csr.T @ P) / ((R_hat.T @ P) + reg * Q + eps)

            P_f32 = P.astype(np.float32)
            Q_f32 = Q.astype(np.float32)

        if not (np.isfinite(P_f32).all() and np.isfinite(Q_f32).all()):
            raise DataError("Trọng số mô hình NMF bị tràn số (NaN/Inf) sau khi huấn luyện.")

        self._P = P_f32
        self._Q = Q_f32

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        return np.dot(self._Q, self._P[inner_uid]).astype(np.float32)
