from collections import OrderedDict
import time
import warnings
import numpy as np
from ..data import Dataset
from ..metrics import RankingMetric
from ..experiment.result import Result
from ..exceptions import EvaluationDataError
from ..utils import get_rng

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

    def _reset(self):
        """Đặt lại bộ sinh số ngẫu nhiên và trạng thái tập kiểm tra."""
        self.rng = get_rng(self.seed)
        self.test_set = self.test_set.reset()

    @staticmethod
    def organize_metrics(metrics):
        """Kiểm tra loại metric, mở rộng nhiều giá trị K và sắp theo tên."""
        if not isinstance(metrics, list):
            raise ValueError('Metrics must be a list')
        ranking_metrics = []
        for metric in metrics:
            if not isinstance(metric, RankingMetric):
                raise ValueError('Each metric must be a RankingMetric instance')
            if hasattr(metric.k, '__len__'):
                ranking_metrics.extend((metric.__class__(k=k) for k in sorted(set(metric.k))))
            else:
                ranking_metrics.append(metric)
        return sorted(ranking_metrics, key=lambda metric: metric.name)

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
            data=train_data, fmt=self.fmt, global_uid_map=uid_map,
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
        test_set = Dataset.build(
            data=test_data, fmt=self.fmt, global_uid_map=evaluation_uid_map.copy(),
            global_iid_map=evaluation_iid_map.copy(), seed=self.seed,
            exclude_unknowns=self.exclude_unknowns,
        )
        val_set = None
        if val_data is not None and len(val_data) > 0:
            val_set = Dataset.build(
                data=val_data, fmt=self.fmt, global_uid_map=evaluation_uid_map.copy(),
                global_iid_map=evaluation_iid_map.copy(), seed=self.seed,
                exclude_unknowns=self.exclude_unknowns,
            )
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
    ):
        """Tính các metric và đóng gói kết quả của một model."""
        metric_avg_results = OrderedDict()
        metric_user_results = OrderedDict()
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
        ranking_metrics = self.organize_metrics(metrics)
        self._reset()
        start = time.time()
        model.fit(self.train_set, self.val_set)
        train_time = time.time() - start
        start = time.time()
        test_result = self.eval(model=model, train_set=self.train_set, test_set=self.test_set, val_set=self.val_set, rating_threshold=self.rating_threshold, exclude_unknowns=self.exclude_unknowns, ranking_metrics=ranking_metrics)
        test_time = time.time() - start
        test_result.metric_avg_results['Train (s)'] = train_time
        test_result.metric_avg_results['Test (s)'] = test_time
        val_result = None
        if show_validation and self.val_set is not None:
            start = time.time()
            val_result = self.eval(model=model, train_set=self.train_set, test_set=self.val_set, val_set=None, rating_threshold=self.rating_threshold, exclude_unknowns=self.exclude_unknowns, ranking_metrics=ranking_metrics)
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
