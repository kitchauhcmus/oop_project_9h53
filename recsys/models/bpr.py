import warnings
from numbers import Integral, Real
from typing import Any

import numpy as np

from recsys.exceptions import DataError, InvalidParameterError
from recsys.models.base import BaseRecommender
from recsys.models.early_stopping import EarlyStopping


class BPR(BaseRecommender):
    """Mô hình Xếp hạng Cá nhân hóa Bayes (Bayesian Personalized Ranking - BPR-MF)."""

    def __init__(
        self,
        k_factors: int = 20,
        learning_rate: float = 0.01,
        reg: float = 0.01,
        n_epochs: int = 50,
        use_bias: bool = True,
        rating_threshold: float | None = None,
        batch_size: int = 256,
        random_state: int | None = 42,
        name: str = "BPR",
        verbose: bool = False,
        early_stopping: bool = False,
        patience: int = 3,
        min_delta: float = 0.0,
    ) -> None:
        super().__init__(name=name, verbose=verbose)
        self._validate_params(
            k_factors,
            learning_rate,
            reg,
            n_epochs,
            use_bias,
            rating_threshold,
            batch_size,
            random_state,
        )
        self._validate_early_stopping(early_stopping, patience, min_delta)

        self._k: int = int(k_factors)
        self._lr: float = float(learning_rate)
        self._reg: float = float(reg)
        self._n_epochs: int = int(n_epochs)
        self._use_bias: bool = bool(use_bias)
        self._rating_threshold: float | None = (
            None if rating_threshold is None else float(rating_threshold)
        )
        self._batch_size: int = int(batch_size)
        self._random_state: int | None = None if random_state is None else int(random_state)
        self._early_stopping: bool = bool(early_stopping)
        self._patience: int = int(patience)
        self._min_delta: float = float(min_delta)

        self._P: np.ndarray = np.array([], dtype=np.float32)
        self._Q: np.ndarray = np.array([], dtype=np.float32)
        self._i_bias: np.ndarray = np.array([], dtype=np.float32)
        self._best_epoch: int | None = None
        self._epochs_run: int = 0

    @staticmethod
    def _validate_params(
        k_factors: int,
        lr: float,
        reg: float,
        n_epochs: int,
        use_bias: bool,
        rating_threshold: float | None,
        batch_size: int,
        random_state: int | None,
    ) -> None:
        if isinstance(k_factors, (bool, np.bool_)) or not isinstance(k_factors, Integral) or k_factors <= 0:
            raise InvalidParameterError("k_factors phải là số nguyên dương.")
        if isinstance(lr, (bool, np.bool_)) or not isinstance(lr, Real) or not np.isfinite(lr) or lr <= 0:
            raise InvalidParameterError("learning_rate phải lớn hơn 0.")
        if isinstance(reg, (bool, np.bool_)) or not isinstance(reg, Real) or not np.isfinite(reg) or reg < 0:
            raise InvalidParameterError("Hệ số điều chuẩn (reg) không được âm.")
        if isinstance(n_epochs, (bool, np.bool_)) or not isinstance(n_epochs, Integral) or n_epochs <= 0:
            raise InvalidParameterError("n_epochs phải là số nguyên dương.")
        if not isinstance(use_bias, (bool, np.bool_)):
            raise InvalidParameterError("use_bias phải là kiểu boolean.")
        if rating_threshold is not None and (
            isinstance(rating_threshold, (bool, np.bool_))
            or not isinstance(rating_threshold, Real)
            or not np.isfinite(rating_threshold)
        ):
            raise InvalidParameterError("rating_threshold phải là số thực hữu hạn hoặc None.")
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size <= 0:
            raise InvalidParameterError("batch_size phải là số nguyên dương.")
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

        if self._rating_threshold is None:
            pos_u = u_indices
            pos_i = i_indices
        else:
            pos_mask = ratings >= self._rating_threshold
            pos_u = u_indices[pos_mask]
            pos_i = i_indices[pos_mask]

        if len(pos_u) == 0:
            raise DataError(
                f"Không có tương tác dương nào đạt ngưỡng rating_threshold={self._rating_threshold}."
            )

        user_pos_sets: list[set[int]] = [set() for _ in range(n_users)]
        for u, i in zip(pos_u.tolist(), pos_i.tolist()):
            user_pos_sets[u].add(i)

        user_has_neg = np.array([len(pos_set) < n_items for pos_set in user_pos_sets], dtype=bool)
        valid_pairs = user_has_neg[pos_u]
        train_u = pos_u[valid_pairs]
        train_i = pos_i[valid_pairs]

        rng = np.random.default_rng(self._random_state)
        P = rng.normal(0.0, 0.05, size=(n_users, self._k)).astype(np.float64)
        Q = rng.normal(0.0, 0.05, size=(n_items, self._k)).astype(np.float64)
        i_bias = np.zeros(n_items, dtype=np.float64)

        val_pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if self._early_stopping and n_items > 1:
            val_triplets = self._validation_triplets()
            if val_triplets is not None:
                vu, vi, vr = val_triplets
                if self._rating_threshold is not None:
                    mask = vr >= self._rating_threshold
                    vu, vi = vu[mask], vi[mask]
                if len(vu) > 0:
                    val_rng = np.random.default_rng(
                        None if self._random_state is None else self._random_state + 1
                    )
                    vj = np.empty(len(vu), dtype=np.int64)
                    for idx_v, (u_v, i_v) in enumerate(zip(vu.tolist(), vi.tolist())):
                        pos_set = user_pos_sets[u_v]
                        chosen = int(val_rng.integers(0, n_items))
                        for _ in range(20):
                            if chosen != i_v and chosen not in pos_set:
                                break
                            chosen = int(val_rng.integers(0, n_items))
                        if chosen == i_v:
                            chosen = (i_v + 1) % n_items
                        vj[idx_v] = chosen
                    val_pairs = (vu, vi, vj)

        stopper = (
            EarlyStopping(patience=self._patience, min_delta=self._min_delta, higher_better=True)
            if val_pairs is not None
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

        n_samples = len(train_u)
        with np.errstate(over="ignore", invalid="ignore"):
            if n_samples > 0:
                dense_neg_pools: dict[int, np.ndarray] = {}
                all_items = np.arange(n_items, dtype=np.int32)
                order = np.arange(n_samples, dtype=np.int32)
                lr = self._lr
                reg = self._reg
                use_bias = self._use_bias
                batch_size = self._batch_size

                for epoch_idx in range(self._n_epochs):
                    rng.shuffle(order)
                    for start in range(0, n_samples, batch_size):
                        batch_idx = order[start : start + batch_size]
                        u_batch = train_u[batch_idx]
                        i_batch = train_i[batch_idx]

                        j_batch = rng.integers(0, n_items, size=len(batch_idx), dtype=np.int32)
                        for pos_idx, (u_val, j_val) in enumerate(zip(u_batch.tolist(), j_batch.tolist())):
                            pos_set = user_pos_sets[u_val]
                            if j_val in pos_set:
                                if len(pos_set) * 2 <= n_items:
                                    candidate = j_val
                                    while candidate in pos_set:
                                        candidate = int(rng.integers(0, n_items))
                                    j_batch[pos_idx] = candidate
                                else:
                                    pool = dense_neg_pools.get(u_val)
                                    if pool is None:
                                        pool = all_items[~np.isin(all_items, list(pos_set))]
                                        dense_neg_pools[u_val] = pool
                                    j_batch[pos_idx] = pool[int(rng.integers(0, len(pool)))]

                        pu = P[u_batch]
                        qi = Q[i_batch]
                        qj = Q[j_batch]

                        x_uij = np.einsum("ij,ij->i", pu, qi - qj)
                        if use_bias:
                            x_uij = x_uij + i_bias[i_batch] - i_bias[j_batch]

                        weights = 1.0 / (1.0 + np.exp(np.clip(x_uij, -50.0, 50.0)))
                        w_col = weights[:, None]

                        u_counts = np.bincount(u_batch, minlength=n_users)
                        item_counts = np.bincount(i_batch, minlength=n_items) + np.bincount(
                            j_batch, minlength=n_items
                        )
                        u_scale = (lr / u_counts[u_batch])[:, None]
                        i_scale = lr / item_counts[i_batch]
                        j_scale = lr / item_counts[j_batch]

                        np.add.at(P, u_batch, u_scale * (w_col * (qi - qj) - reg * pu))
                        np.add.at(Q, i_batch, i_scale[:, None] * (w_col * pu - reg * qi))
                        np.add.at(Q, j_batch, j_scale[:, None] * (-w_col * pu - reg * qj))

                        if use_bias:
                            bi = i_bias[i_batch]
                            bj = i_bias[j_batch]
                            np.add.at(i_bias, i_batch, i_scale * (weights - reg * bi))
                            np.add.at(i_bias, j_batch, j_scale * (-weights - reg * bj))

                    self._epochs_run = epoch_idx + 1
                    if stopper is not None:
                        vu, vi, vj = val_pairs
                        x_ui = np.einsum("ij,ij->i", P[vu], Q[vi])
                        x_uj = np.einsum("ij,ij->i", P[vu], Q[vj])
                        if use_bias:
                            x_ui = x_ui + i_bias[vi]
                            x_uj = x_uj + i_bias[vj]
                        val_auc = float(np.mean(x_ui > x_uj))
                        if self._verbose:
                            print(f"[{self._name}] epoch={self._epochs_run} val_auc={val_auc:.6f}")
                        should_stop = stopper.update(
                            val_auc,
                            self._epochs_run,
                            lambda: {"P": P, "Q": Q, "i_bias": i_bias},
                        )
                        if should_stop:
                            break
                    elif self._verbose:
                        print(f"[{self._name}] epoch={self._epochs_run}/{self._n_epochs}")

                if stopper is not None and stopper.best_state is not None:
                    P = stopper.best_state["P"]
                    Q = stopper.best_state["Q"]
                    i_bias = stopper.best_state["i_bias"]
                    self._best_epoch = stopper.best_epoch

            P_f32 = P.astype(np.float32)
            Q_f32 = Q.astype(np.float32)
            b_f32 = i_bias.astype(np.float32)

        if not (np.isfinite(P_f32).all() and np.isfinite(Q_f32).all() and np.isfinite(b_f32).all()):
            raise DataError("Trọng số mô hình BPR bị tràn số (NaN/Inf); hãy giảm learning_rate hoặc reg.")

        self._P = P_f32
        self._Q = Q_f32
        self._i_bias = b_f32

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        scores = np.dot(self._Q, self._P[inner_uid])
        if self._use_bias:
            scores = scores + self._i_bias
        return scores.astype(np.float32)

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "BPR":
        self._check_fitted()
        self._validate_partial_fit_rating(rating)
        u = self._to_inner_uid(raw_uid)
        i = self._to_inner_iid(raw_iid)
        n_items = self._train_set.num_items
        if n_items <= 1:
            return self
        rng = np.random.default_rng(self._random_state)
        j = int(rng.integers(0, n_items - 1))
        if j >= i:
            j += 1
        pu = self._P[u].astype(np.float64, copy=True)
        qi = self._Q[i].astype(np.float64, copy=True)
        qj = self._Q[j].astype(np.float64, copy=True)
        x_uij = float(np.dot(pu, qi - qj))
        if self._use_bias:
            x_uij += float(self._i_bias[i]) - float(self._i_bias[j])
        weight = 1.0 / (1.0 + np.exp(np.clip(x_uij, -30.0, 30.0)))
        lr, reg = self._lr, self._reg
        self._P[u] = (pu + lr * (weight * (qi - qj) - reg * pu)).astype(np.float32)
        self._Q[i] = (qi + lr * (weight * pu - reg * qi)).astype(np.float32)
        self._Q[j] = (qj + lr * (-weight * pu - reg * qj)).astype(np.float32)
        if self._use_bias:
            bi, bj = float(self._i_bias[i]), float(self._i_bias[j])
            self._i_bias[i] = np.float32(bi + lr * (weight - reg * bi))
            self._i_bias[j] = np.float32(bj + lr * (-weight - reg * bj))
        return self
