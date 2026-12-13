from collections import defaultdict
from numbers import Integral, Real
from typing import Any

import numpy as np

from recsys.exceptions import DataError, InvalidParameterError
from recsys.models.base_sequential import BaseNextItemRecommender


class FPMC(BaseNextItemRecommender):
    """Mô hình Factorized Personalized Markov Chains (FPMC) thuần NumPy với BPR loss."""

    def __init__(
        self,
        k_factors: int = 20,
        learning_rate: float = 0.05,
        reg: float = 0.01,
        n_epochs: int = 30,
        batch_size: int = 256,
        random_state: int | None = 42,
        name: str = "FPMC",
        verbose: bool = False,
    ) -> None:
        super().__init__(name=name, verbose=verbose)
        self._validate_params(k_factors, learning_rate, reg, n_epochs, batch_size, random_state)

        self._k: int = int(k_factors)
        self._lr: float = float(learning_rate)
        self._reg: float = float(reg)
        self._n_epochs: int = int(n_epochs)
        self._batch_size: int = int(batch_size)
        self._random_state: int | None = None if random_state is None else int(random_state)

        self._VUI: np.ndarray = np.array([], dtype=np.float32)
        self._VIU: np.ndarray = np.array([], dtype=np.float32)
        self._VIL: np.ndarray = np.array([], dtype=np.float32)
        self._VLI: np.ndarray = np.array([], dtype=np.float32)
        self._last_item: np.ndarray = np.array([], dtype=np.int32)

    @staticmethod
    def _validate_params(
        k_factors: Any,
        lr: Any,
        reg: Any,
        n_epochs: Any,
        batch_size: Any,
        random_state: Any,
    ) -> None:
        if isinstance(k_factors, (bool, np.bool_)) or not isinstance(k_factors, Integral) or k_factors <= 0:
            raise InvalidParameterError("k_factors phải là số nguyên dương.")
        if isinstance(lr, (bool, np.bool_)) or not isinstance(lr, Real) or not np.isfinite(lr) or lr <= 0:
            raise InvalidParameterError("learning_rate phải lớn hơn 0.")
        if isinstance(reg, (bool, np.bool_)) or not isinstance(reg, Real) or not np.isfinite(reg) or reg < 0:
            raise InvalidParameterError("Hệ số điều chuẩn (reg) không được âm.")
        if isinstance(n_epochs, (bool, np.bool_)) or not isinstance(n_epochs, Integral) or n_epochs <= 0:
            raise InvalidParameterError("n_epochs phải là số nguyên dương.")
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size <= 0:
            raise InvalidParameterError("batch_size phải là số nguyên dương.")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, Integral)
        ):
            raise InvalidParameterError("random_state phải là số nguyên hoặc None.")

    @classmethod
    def _extract_sequences(cls, train_set: Any) -> tuple[dict[int, list[int]], int, int]:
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

        baskets = getattr(train_set, "baskets", None)
        sequences: dict[int, list[int]] = defaultdict(list)
        if isinstance(baskets, dict) and len(baskets) > 0:
            for u, user_baskets in baskets.items():
                u_int = int(u)
                if not (0 <= u_int < n_users):
                    raise DataError("Chỉ số user trong baskets vượt phạm vi num_users.")
                for basket in user_baskets:
                    for item in basket:
                        i_int = int(item)
                        if not (0 <= i_int < n_items):
                            raise DataError("Chỉ số item trong baskets vượt phạm vi num_items.")
                        if not sequences[u_int] or sequences[u_int][-1] != i_int:
                            sequences[u_int].append(i_int)
            return sequences, n_users, n_items

        u_raw, i_raw, r_raw = cls._extract_triplets(train_set)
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

        u_i64 = u_arr.astype(np.int64)
        i_i64 = i_arr.astype(np.int64)
        if np.any(u_i64 < 0) or np.any(u_i64 >= n_users) or np.any(i_i64 < 0) or np.any(i_i64 >= n_items):
            raise DataError("Chỉ số user/item vượt ngoài phạm vi num_users hoặc num_items.")

        timestamps = getattr(train_set, "timestamps", None)
        if timestamps is not None:
            ts_arr = np.asarray(timestamps)
            if ts_arr.ndim == 1 and len(ts_arr) == len(u_i64):
                orig_idx = np.arange(len(u_i64), dtype=np.int64)
                order = np.lexsort((orig_idx, ts_arr.astype(np.int64), u_i64))
            else:
                order = np.argsort(u_i64, kind="stable")
        else:
            order = np.argsort(u_i64, kind="stable")

        for u_val, i_val in zip(u_i64[order].tolist(), i_i64[order].tolist()):
            seq = sequences[u_val]
            if not seq or seq[-1] != i_val:
                seq.append(i_val)
        return sequences, n_users, n_items

    def _fit_internal(self, train_set: Any) -> None:
        sequences, n_users, n_items = self._extract_sequences(train_set)

        sample_u: list[int] = []
        sample_prev: list[int] = []
        sample_i: list[int] = []
        last_item = np.full(n_users, -1, dtype=np.int32)

        for u, seq in sequences.items():
            if not seq:
                continue
            last_item[u] = seq[-1]
            prev = -1
            for item in seq:
                sample_u.append(u)
                sample_prev.append(prev)
                sample_i.append(item)
                prev = item

        if not sample_u:
            raise DataError("Không có chuỗi tương tác hợp lệ để huấn luyện FPMC.")

        train_u = np.asarray(sample_u, dtype=np.int32)
        train_prev = np.asarray(sample_prev, dtype=np.int32)
        train_i = np.asarray(sample_i, dtype=np.int32)

        rng = np.random.default_rng(self._random_state)
        k = self._k
        VUI = rng.normal(0.0, 0.05, size=(n_users, k)).astype(np.float64)
        VIU = rng.normal(0.0, 0.05, size=(n_items, k)).astype(np.float64)
        VIL = rng.normal(0.0, 0.05, size=(n_items, k)).astype(np.float64)
        VLI = rng.normal(0.0, 0.05, size=(n_items, k)).astype(np.float64)

        n_samples = len(train_u)
        with np.errstate(over="ignore", invalid="ignore"):
            if n_items > 1 and n_samples > 0:
                order = np.arange(n_samples, dtype=np.int32)
                lr = self._lr
                reg = self._reg
                batch_size = self._batch_size

                for _ in range(self._n_epochs):
                    rng.shuffle(order)
                    for start in range(0, n_samples, batch_size):
                        batch_idx = order[start : start + batch_size]
                        u_batch = train_u[batch_idx]
                        prev_batch = train_prev[batch_idx]
                        i_batch = train_i[batch_idx]

                        j_batch = rng.integers(0, n_items, size=len(batch_idx), dtype=np.int32)
                        for _ in range(10):
                            eq = j_batch == i_batch
                            if not np.any(eq):
                                break
                            j_batch[eq] = rng.integers(
                                0, n_items, size=int(np.count_nonzero(eq)), dtype=np.int32
                            )
                        still_eq = j_batch == i_batch
                        if np.any(still_eq):
                            j_batch[still_eq] = (i_batch[still_eq] + 1) % n_items

                        vui = VUI[u_batch]
                        viu_i = VIU[i_batch]
                        viu_j = VIU[j_batch]
                        x_uij = np.einsum("ij,ij->i", vui, viu_i - viu_j)

                        has_prev = prev_batch >= 0
                        if np.any(has_prev):
                            p_l = prev_batch[has_prev]
                            p_i = i_batch[has_prev]
                            p_j = j_batch[has_prev]
                            vli_l = VLI[p_l]
                            vil_i = VIL[p_i]
                            vil_j = VIL[p_j]
                            x_uij[has_prev] += np.einsum("ij,ij->i", vil_i - vil_j, vli_l)

                        w = 1.0 / (1.0 + np.exp(np.clip(x_uij, -50.0, 50.0)))
                        w_col = w[:, None]

                        u_counts = np.bincount(u_batch, minlength=n_users)
                        ij_counts = np.bincount(i_batch, minlength=n_items) + np.bincount(
                            j_batch, minlength=n_items
                        )
                        u_scale = (lr / u_counts[u_batch])[:, None]
                        i_scale = (lr / ij_counts[i_batch])[:, None]
                        j_scale = (lr / ij_counts[j_batch])[:, None]

                        np.add.at(VUI, u_batch, u_scale * (w_col * (viu_i - viu_j) - reg * vui))
                        np.add.at(VIU, i_batch, i_scale * (w_col * vui - reg * viu_i))
                        np.add.at(VIU, j_batch, j_scale * (-w_col * vui - reg * viu_j))

                        if np.any(has_prev):
                            w_p = w[has_prev][:, None]
                            l_counts = np.bincount(p_l, minlength=n_items)
                            ij_p_counts = np.bincount(p_i, minlength=n_items) + np.bincount(
                                p_j, minlength=n_items
                            )
                            l_scale = (lr / l_counts[p_l])[:, None]
                            pi_scale = (lr / ij_p_counts[p_i])[:, None]
                            pj_scale = (lr / ij_p_counts[p_j])[:, None]

                            np.add.at(VLI, p_l, l_scale * (w_p * (vil_i - vil_j) - reg * vli_l))
                            np.add.at(VIL, p_i, pi_scale * (w_p * vli_l - reg * vil_i))
                            np.add.at(VIL, p_j, pj_scale * (-w_p * vli_l - reg * vil_j))

            vui_f32 = VUI.astype(np.float32)
            viu_f32 = VIU.astype(np.float32)
            vil_f32 = VIL.astype(np.float32)
            vli_f32 = VLI.astype(np.float32)

        if not (
            np.isfinite(vui_f32).all()
            and np.isfinite(viu_f32).all()
            and np.isfinite(vil_f32).all()
            and np.isfinite(vli_f32).all()
        ):
            raise DataError("Trọng số mô hình FPMC bị tràn số (NaN/Inf); hãy giảm learning_rate hoặc reg.")

        self._VUI = vui_f32
        self._VIU = viu_f32
        self._VIL = vil_f32
        self._VLI = vli_f32
        self._last_item = last_item

    def _score_next_item(
        self,
        user_idx: int | None,
        item_history: tuple[int, ...],
    ) -> np.ndarray:
        last_iid = item_history[-1] if item_history else -1
        if user_idx is None:
            if last_iid >= 0:
                return np.dot(self._VIL, self._VLI[last_iid]).astype(np.float32)
            return np.zeros(self._VIU.shape[0], dtype=np.float32)

        scores = np.dot(self._VIU, self._VUI[user_idx])
        if last_iid >= 0:
            scores = scores + np.dot(self._VIL, self._VLI[last_iid])
        return scores.astype(np.float32)

    def _score_all_items(self, inner_uid: int) -> np.ndarray:
        last_iid = int(self._last_item[inner_uid]) if inner_uid < len(self._last_item) else -1
        hist = (last_iid,) if last_iid >= 0 else ()
        return self._score_next_item(inner_uid, hist)

    def partial_fit(self, raw_uid: str, raw_iid: str, rating: float = 1.0) -> "FPMC":
        """Cập nhật trực tuyến một bước BPR-FPMC và cập nhật mục cuối cùng của user."""
        self._check_fitted()
        self._validate_partial_fit_rating(rating)
        u = self._to_inner_uid(raw_uid)
        i = self._to_inner_iid(raw_iid)

        n_items = self._VIU.shape[0]
        prev = int(self._last_item[u]) if u < len(self._last_item) else -1

        if n_items > 1:
            rng = np.random.default_rng()
            j = int(rng.integers(0, n_items))
            if j == i:
                j = (i + 1) % n_items

            vui = self._VUI[u].astype(np.float64)
            viu_i = self._VIU[i].astype(np.float64)
            viu_j = self._VIU[j].astype(np.float64)
            x_uij = float(np.dot(vui, viu_i - viu_j))

            if prev >= 0:
                vli_l = self._VLI[prev].astype(np.float64)
                vil_i = self._VIL[i].astype(np.float64)
                vil_j = self._VIL[j].astype(np.float64)
                x_uij += float(np.dot(vil_i - vil_j, vli_l))

            w = 1.0 / (1.0 + float(np.exp(np.clip(x_uij, -50.0, 50.0))))
            lr = self._lr
            reg = self._reg

            self._VUI[u] = (vui + lr * (w * (viu_i - viu_j) - reg * vui)).astype(np.float32)
            self._VIU[i] = (viu_i + lr * (w * vui - reg * viu_i)).astype(np.float32)
            self._VIU[j] = (viu_j + lr * (-w * vui - reg * viu_j)).astype(np.float32)

            if prev >= 0:
                self._VLI[prev] = (vli_l + lr * (w * (vil_i - vil_j) - reg * vli_l)).astype(np.float32)
                self._VIL[i] = (vil_i + lr * (w * vli_l - reg * vil_i)).astype(np.float32)
                self._VIL[j] = (vil_j + lr * (-w * vli_l - reg * vil_j)).astype(np.float32)

        if u < len(self._last_item):
            self._last_item[u] = i
        return self
