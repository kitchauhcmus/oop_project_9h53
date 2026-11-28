from collections import OrderedDict
from math import ceil, isfinite
from numbers import Integral, Real
import time
import warnings
import numpy as np
from ..data import Dataset
from ..metrics import RankingMetric, RatingMetric
from ..models.base import BaseRecommender
from ..experiment.result import Result
from ..exceptions import EvaluationDataError
from ..utils import get_rng


class _EmptyEvaluationDataset(Dataset):
    """A held-out split with no interactions left after filtering unknown IDs."""

    def __init__(self, uid_map, iid_map, fmt, seed):
        self.uid_map, self.iid_map = uid_map, iid_map
        self.num_users, self.num_items = len(uid_map), len(iid_map)
        self.num_ratings = 0
        self.uir_tuple = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                          np.empty(0, dtype=np.float64))
        self.timestamps = np.empty(0, dtype=np.int64) if fmt.upper() == 'UIRT' else None
        self.max_rating = self.min_rating = self.global_mean = float('nan')
        self.seed, self.rng = seed, get_rng(seed)
        self._csr_matrix = self._csc_matrix = None


def _check_known_ids(train_set: Dataset, dataset: Dataset):
    """
    Báo lỗi nếu tập đánh giá có user/item chưa xuất hiện trong train.
    train_set: tập dữ liệu dùng để huấn luyện, làm mốc xác định user/item đã biết.
    dataset: tập cần kiểm tra, có thể là test hoặc validation. Nếu là None thì bỏ qua.
    """
    if dataset is None:
        return
    users, items, _ = dataset.uir_tuple
    has_unknown_users = np.any(users >= train_set.num_users)
    has_unknown_items = np.any(items >= train_set.num_items)
    if has_unknown_users or has_unknown_items:
        raise EvaluationDataError(
            "Evaluation data contains users/items not present in training data. "
            "Use exclude_unknowns=True when building datasets."
        )


def rating_eval(model, metrics, train_set, test_set, exclude_unknowns=True):
    """Compute errors over all ratings and separately for each user."""
    if not metrics:
        return [], []
    if not exclude_unknowns:
        _check_known_ids(train_set, test_set)

    users, items, ratings = test_set.uir_tuple
    if exclude_unknowns:
        known = (users < train_set.num_users) & (items < train_set.num_items)
        users, items, ratings = users[known], items[known], ratings[known]
    if len(ratings) == 0:
        warnings.warn('No ratings to evaluate; metrics are undefined (NaN).',
                      RuntimeWarning, stacklevel=2)
        return [float('nan') for _ in metrics], [{} for _ in metrics]

    score = getattr(model, 'score', None)
    if not callable(score):
        raise ValueError(f'Model {model.name} must implement score() for rating metrics')
    # The default recommender already computes the whole catalog in score().
    use_catalog_scores = getattr(type(model), 'score', None) is BaseRecommender.score
    predictions = np.empty(len(ratings), dtype=float)
    user_results = [{} for _ in metrics]
    user_order = np.argsort(users, kind='stable')
    boundaries = np.flatnonzero(np.diff(users[user_order])) + 1
    for indices in np.split(user_order, boundaries):
        user = int(users[indices[0]])
        actual = ratings[indices]
        user_items = items[indices]
        if use_catalog_scores:
            predicted = np.asarray(score(user))[user_items]
        else:
            predicted = np.fromiter((score(user, int(item)) for item in user_items),
                                    dtype=float, count=len(user_items))
        predictions[indices] = predicted
        for metric, results in zip(metrics, user_results):
            results[user] = metric.compute(gt_ratings=actual, pd_ratings=predicted)
    averages = [metric.compute(gt_ratings=ratings, pd_ratings=predictions) for metric in metrics]
    return averages, user_results


def ranking_eval(
    model,  # Model đã huấn luyện, dùng để lấy thứ hạng và điểm dự đoán.
    metrics,  # Danh sách metric cần tính cho model.
    train_set: Dataset,  # Dataset train dùng để xác định user/item đã biết.
    test_set: Dataset,  # Dataset cần chấm điểm trong lần đánh giá này.
    val_set: Dataset,  # Dataset validation; None nếu không sử dụng.
    rating_threshold=1.0,  # Rating từ ngưỡng này trở lên được xem là positive.
    exclude_unknowns=True,  # Bật để giới hạn user/item trong phạm vi train.
):
    """Chấm điểm từng user, trả (điểm trung bình, điểm chi tiết theo user)."""
    if not metrics:
        return ([], [])

    # 1. Chuẩn bị ma trận và kiểm tra user/item chưa biết.
    train_matrix = train_set.csr_matrix
    test_matrix = test_set.csr_matrix
    val_matrix = None
    if val_set is not None:
        val_matrix = val_set.csr_matrix

    if not exclude_unknowns:
        _check_known_ids(train_set, test_set)
        _check_known_ids(train_set, val_set)

    def pos_items(matrix, user_idx):
        """Lấy item có rating đạt ngưỡng; trả [] nếu tập này không có user."""
        if matrix is None or user_idx >= matrix.shape[0]:
            return []
        row = matrix.getrow(user_idx)
        return row.indices[row.data >= rating_threshold].tolist()

    # Mỗi metric có một dict: {ID user: điểm của user}.
    user_results = [{} for _ in metrics]
    test_users = set(test_set.uir_tuple[0])

    for user_idx in test_users:
        if exclude_unknowns and user_idx >= train_set.num_users:
            continue

        # 2. Tìm positive trong từng tập; không chấm user thiếu positive ở test.
        test_positive_items = pos_items(test_matrix, user_idx)
        if not test_positive_items:
            continue
        train_positive_items = pos_items(train_matrix, user_idx)
        val_positive_items = pos_items(val_matrix, user_idx)

        # 3. Đánh dấu item: 1 là được chọn, 0 là không được chọn.
        positive_mask = np.zeros(test_set.num_items, dtype=int)
        positive_mask[test_positive_items] = 1

        # Negative không bao gồm positive của test, train hoặc validation.
        negative_mask = np.ones(test_set.num_items, dtype=int)
        all_positive_items = test_positive_items + train_positive_items + val_positive_items
        negative_mask[all_positive_items] = 0

        if exclude_unknowns:
            positive_mask = positive_mask[:train_set.num_items]
            negative_mask = negative_mask[:train_set.num_items]

        # flatnonzero trả vị trí các số 1, cũng chính là ID item nội bộ.
        positive_items = np.flatnonzero(positive_mask)
        negative_items = np.flatnonzero(negative_mask)
        candidate_items = np.flatnonzero(positive_mask + negative_mask)
        if len(positive_items) == 0:
            continue  # Sau khi lọc item chưa biết, có thể không còn positive.

        # 4. Xếp hạng ứng viên rồi tính điểm từng metric cho user hiện tại.
        ranked_items, predicted_scores = model.rank(
            user_idx=user_idx,
            item_indices=candidate_items,
        )
        # predicted_scores giữ thứ tự candidate_items, không theo ranked_items.
        for metric_idx, metric in enumerate(metrics):
            score = metric.compute(
                gt_pos=positive_items,
                gt_neg=negative_items,
                pd_rank=ranked_items,
                pd_scores=predicted_scores,
                item_indices=candidate_items,
            )
            user_results[metric_idx][user_idx] = score

    # 5. Lấy trung bình điểm các user; không có user hợp lệ thì trả NaN.
    if not any(user_results):
        warnings.warn(
            'No users with positive test items; metrics are undefined (NaN).',
            RuntimeWarning,
            stacklevel=2,
        )

    avg_results = []
    for scores in user_results:
        if scores:
            average = sum(scores.values()) / len(scores)
        else:
            average = float('nan')
        avg_results.append(average)

    return (avg_results, user_results)


class BaseMethod:
    """Chuẩn bị dữ liệu và đánh giá model trên tập kiểm tra, tập xác thực."""

    _allow_pair_overlap = False
    _allow_empty_eval = False


    def __init__(
        self,
        data=None,  # Dữ liệu tương tác đầu vào để chia và đánh giá.
        fmt='UIR',  # Định dạng tương tác: UIR hoặc UIRT (có timestamp).
        rating_threshold=1.0,  # Rating từ ngưỡng này trở lên được xem là positive.
        seed=None,  # Seed để tái lập thao tác ngẫu nhiên với cùng dữ liệu.
        exclude_unknowns=True,  # Bật để loại user/item chưa có trong train khi tạo dữ liệu đánh giá.
        **kwargs,  # Tùy chọn bổ sung: ánh xạ ID global_uid_map, global_iid_map.
    ):
        self.data = data
        self.fmt = fmt
        self.train_set = None
        self.test_set = None
        self.val_set = None
        self.rating_threshold = rating_threshold
        self.exclude_unknowns = exclude_unknowns
        self.seed = seed
        self.rng = get_rng(seed)
        self.global_uid_map = kwargs.get('global_uid_map', OrderedDict())
        self.global_iid_map = kwargs.get('global_iid_map', OrderedDict())

    @property
    def total_users(self):
        return len(self.global_uid_map)

    @property
    def total_items(self):
        return len(self.global_iid_map)

    @property
    def _dataset_format(self):
        return self.fmt

    @staticmethod
    def _size_to_count(size, name, data_size):
        """Convert a split fraction or count to an integer count."""
        if size is None:
            return 0
        if isinstance(size, bool) or not isinstance(size, Real) or not isfinite(size) or size < 0:
            raise ValueError(f'{name} must be a finite non-negative number')
        if size < 1:
            return ceil(size * data_size)
        if size != int(size):
            raise ValueError(f'{name} must be a whole interaction count when >= 1')
        return int(size)

    @staticmethod
    def validate_size(val_size, test_size, data_size):
        """Return train, validation, and test counts with a non-empty training split."""
        if isinstance(data_size, bool) or not isinstance(data_size, Integral) or data_size <= 0:
            raise ValueError('data_size must be a positive integer')

        val_count = BaseMethod._size_to_count(val_size, 'val_size', data_size)
        test_count = BaseMethod._size_to_count(test_size, 'test_size', data_size)
        holdout_count = val_count + test_count
        if holdout_count >= data_size:
            raise ValueError(
                f'val_size + test_size ({holdout_count}) should be smaller than data_size={data_size}'
            )
        return int(data_size - holdout_count), int(val_count), int(test_count)

    @staticmethod
    def _check_unique_pairs(data):
        """Reject duplicate user-item pairs before splitting interactions."""
        pairs = {(row[0], row[1]) for row in data}
        if len(pairs) != len(data):
            raise ValueError('Duplicate user-item pairs must be resolved before splitting')

    @staticmethod
    def _group_split_bounds(size, test_size, val_size):
        """Keep one training entry per group and allocate test before validation."""
        n_test = min(BaseMethod._size_to_count(test_size, 'test_size', size), size - 1)
        test_start = size - n_test
        n_val = min(BaseMethod._size_to_count(val_size, 'val_size', size), test_start - 1)
        return test_start - n_val, test_start

    @staticmethod
    def _extract_timestamp(row):
        """Read an integer timestamp from the fourth field of a row."""
        try:
            value = row[3]
            timestamp = int(value)
            if (isinstance(value, bool) or not isinstance(value, (Real, str))
                    or (not isinstance(value, str) and value != timestamp)):
                raise ValueError
        except (IndexError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('Each timestamped interaction must have an integer timestamp') from error
        return timestamp

    def _reset(self):
        """Đặt lại bộ sinh số ngẫu nhiên và trạng thái tập kiểm tra."""
        self.rng = get_rng(self.seed)
        self.test_set = self.test_set.reset()

    @staticmethod
    def organize_metrics(metrics):
        """Kiểm tra loại metric, mở rộng nhiều giá trị K và sắp theo tên."""
        if not isinstance(metrics, list):
            raise ValueError('Metrics must be a list')
        organized = []
        for metric in metrics:
            if not isinstance(metric, (RankingMetric, RatingMetric)):
                raise ValueError('Each metric must be a RankingMetric or RatingMetric instance')
            if isinstance(metric, RankingMetric) and hasattr(metric.k, '__len__'):
                organized.extend(metric.__class__(k=k) for k in sorted(set(metric.k)))
            else:
                organized.append(metric)
        return sorted(organized, key=lambda metric: metric.name)

    def _build_evaluation_dataset(self, data, uid_map, iid_map):
        uid_map, iid_map = uid_map.copy(), iid_map.copy()
        fmt = self._dataset_format
        try:
            return Dataset.build(data=data, fmt=fmt, global_uid_map=uid_map, global_iid_map=iid_map,
                                 seed=self.seed, exclude_unknowns=self.exclude_unknowns)
        except ValueError as error:
            # Dataset.build validates rows before filtering and rejects an empty result.
            if not self._allow_empty_eval or error.args != ('data is empty after filtering',):
                raise
            return _EmptyEvaluationDataset(uid_map, iid_map, fmt, self.seed)

    def build_datasets(
        self,
        train_data,  # Các tương tác train chưa chuyển thành Dataset.
        test_data,  # Các tương tác test chưa chuyển thành Dataset.
        val_data=None,  # Các tương tác validation; None nếu không sử dụng.
    ):
        if train_data is None or len(train_data) == 0:
            raise ValueError('train_data is required but None or empty!')
        if test_data is None or len(test_data) == 0:
            raise ValueError('test_data is required but None or empty!')
        # So sánh ID gốc trước khi tạo Dataset hoặc lọc unknown.
        if not self._allow_pair_overlap:
            split_pairs = {}
            for name, rows in (('train', train_data), ('test', test_data), ('validation', val_data)):
                if rows is None:
                    continue
                pairs = {(row[0], row[1]) for row in rows}
                for other_name, other_pairs in split_pairs.items():
                    if pairs & other_pairs:
                        raise ValueError(f'{name} and {other_name} contain overlapping user-item pairs')
                split_pairs[name] = pairs
        # Tạo bằng ánh xạ mới; nếu có lỗi, các Dataset cũ vẫn nguyên vẹn.
        uid_map, iid_map = OrderedDict(), OrderedDict()
        train_set = Dataset.build(
            data=train_data, fmt=self._dataset_format, global_uid_map=uid_map,
            global_iid_map=iid_map, seed=self.seed, exclude_unknowns=False,
        )
        # Build the complete evaluation namespace separately from train_set.
        # Copies given to each Dataset keep their internal IDs consistent while
        # preventing unknown evaluation IDs from mutating the training maps.
        evaluation_uid_map = train_set.uid_map.copy()
        evaluation_iid_map = train_set.iid_map.copy()
        if not self.exclude_unknowns:
            for rows in (test_data, val_data):
                if rows is None:
                    continue
                for row in rows:
                    if len(row) < 2:
                        continue  # Dataset.build() reports the malformed row.
                    evaluation_uid_map.setdefault(row[0], len(evaluation_uid_map))
                    evaluation_iid_map.setdefault(row[1], len(evaluation_iid_map))
        test_set = self._build_evaluation_dataset(test_data, evaluation_uid_map, evaluation_iid_map)
        val_set = None
        if val_data is not None and len(val_data) > 0:
            val_set = self._build_evaluation_dataset(val_data, evaluation_uid_map, evaluation_iid_map)
        # Chỉ thay trạng thái sau khi tất cả các tập được tạo thành công.
        self.global_uid_map = evaluation_uid_map.copy()
        self.global_iid_map = evaluation_iid_map.copy()
        self.train_set, self.test_set, self.val_set = train_set, test_set, val_set
        return self

    @staticmethod
    def eval(
        model,  # Model dùng để huấn luyện hoặc lấy thứ hạng/điểm dự đoán.
        train_set,  # Dataset train dùng để model học và xác định item đã biết.
        test_set,  # Dataset cần chấm điểm trong lần đánh giá này.
        val_set,  # Dataset validation; None nếu không sử dụng.
        rating_threshold,  # Rating từ ngưỡng này trở lên được xem là positive.
        exclude_unknowns,  # Bật để giới hạn ứng viên trong các item đã có ở train.
        ranking_metrics,  # Danh sách ranking metric đã được chuẩn hóa và sắp xếp.
        rating_metrics=(),
    ):
        """Tính các metric và đóng gói kết quả của một model."""
        metric_avg_results = OrderedDict()
        metric_user_results = OrderedDict()
        averages, users = rating_eval(model, rating_metrics, train_set, test_set, exclude_unknowns)
        for metric, average, per_user in zip(rating_metrics, averages, users):
            metric_avg_results[metric.name] = average
            metric_user_results[metric.name] = per_user
        avg_results, user_results = ranking_eval(model=model, metrics=ranking_metrics, train_set=train_set, test_set=test_set, val_set=val_set, rating_threshold=rating_threshold, exclude_unknowns=exclude_unknowns)
        for i, mt in enumerate(ranking_metrics):
            metric_avg_results[mt.name] = avg_results[i]
            metric_user_results[mt.name] = user_results[i]
        return Result(model.name, metric_avg_results, metric_user_results)

    def evaluate(
        self,
        model,  # Model dùng để huấn luyện hoặc lấy thứ hạng/điểm dự đoán.
        metrics,  # Danh sách metric cần tính cho model.
        show_validation=True,  # Có tính và trả thêm điểm validation hay không.
    ):
        """Huấn luyện model và đánh giá trên các tập dữ liệu đã chuẩn bị."""
        if self.train_set is None:
            raise ValueError('train_set is required but None!')
        if self.test_set is None:
            raise ValueError('test_set is required but None!')
        organized = self.organize_metrics(metrics)
        ranking_metrics = [metric for metric in organized if isinstance(metric, RankingMetric)]
        rating_metrics = [metric for metric in organized if isinstance(metric, RatingMetric)]
        evaluation_options = dict(
            model=model, train_set=self.train_set, rating_threshold=self.rating_threshold,
            exclude_unknowns=self.exclude_unknowns, ranking_metrics=ranking_metrics,
        )
        if rating_metrics:
            evaluation_options['rating_metrics'] = rating_metrics
        self._reset()
        start = time.time()
        model.fit(self.train_set, self.val_set)
        train_time = time.time() - start
        start = time.time()
        test_result = self.eval(test_set=self.test_set, val_set=self.val_set, **evaluation_options)
        test_time = time.time() - start
        test_result.metric_avg_results['Train (s)'] = train_time
        test_result.metric_avg_results['Test (s)'] = test_time
        val_result = None
        if show_validation and self.val_set is not None:
            start = time.time()
            val_result = self.eval(test_set=self.val_set, val_set=None, **evaluation_options)
            val_time = time.time() - start
            val_result.metric_avg_results['Time (s)'] = val_time
        return (test_result, val_result)

    @classmethod
    def from_splits(
        cls,
        train_data,  # Các tương tác train chưa chuyển thành Dataset.
        test_data,  # Các tương tác test chưa chuyển thành Dataset.
        val_data=None,  # Các tương tác validation; None nếu không sử dụng.
        fmt='UIR',  # Định dạng tương tác: UIR hoặc UIRT (có timestamp).
        rating_threshold=1.0,  # Rating từ ngưỡng này trở lên được xem là positive.
        exclude_unknowns=False,  # Bật để loại user/item chưa có trong train khi tạo dữ liệu đánh giá.
        seed=None,  # Seed để tái lập thao tác ngẫu nhiên với cùng dữ liệu.
        **kwargs,  # Tùy chọn bổ sung: ánh xạ ID global_uid_map, global_iid_map.
    ):
        """Tạo phương pháp đánh giá từ dữ liệu đã chia sẵn."""
        method = cls(fmt=fmt, rating_threshold=rating_threshold, exclude_unknowns=exclude_unknowns, seed=seed, **kwargs)
        return method.build_datasets(train_data=train_data, test_data=test_data, val_data=val_data)
