from collections import OrderedDict
import time
import warnings
import numpy as np
from tqdm.auto import tqdm
from cornac.data import Dataset
from ..metrics import RankingMetric
from ..experiment.result import Result
from cornac.utils import get_rng

def ranking_eval(
    model,  # Model dùng để huấn luyện hoặc lấy thứ hạng/điểm dự đoán.
    metrics,  # Danh sách metric cần tính cho model.
    train_set,  # Dataset train dùng để model học và xác định item đã biết.
    test_set,  # Dataset cần chấm điểm trong lần đánh giá này.
    val_set=None,  # Dataset validation; None nếu không sử dụng.
    rating_threshold=1.0,  # Rating từ ngưỡng này trở lên được xem là positive.
    exclude_unknowns=True,  # Bật để giới hạn ứng viên trong các item đã có ở train.
    verbose=False,  # Bật để in thông tin và tiến trình chạy.
):
    """Tính điểm xếp hạng cho từng người dùng rồi lấy trung bình."""
    if len(metrics) == 0:
        return ([], [])
    max_k = max((m.k for m in metrics))
    avg_results = []
    user_results = [{} for _ in metrics]
    test_mat = test_set.csr_matrix
    train_mat = train_set.csr_matrix
    val_mat = None if val_set is None else val_set.csr_matrix

    def pos_items(csr_row):
        return [item_idx for item_idx, rating in zip(csr_row.indices, csr_row.data) if rating >= rating_threshold]
    test_user_indices = set(test_set.uir_tuple[0])
    for user_idx in tqdm(test_user_indices, desc='Ranking', disable=not verbose, miniters=100):
        test_pos_items = pos_items(test_mat.getrow(user_idx))
        if len(test_pos_items) == 0:
            continue
        u_gt_pos_mask = np.zeros(test_set.num_items, dtype='int')
        u_gt_pos_mask[test_pos_items] = 1
        val_pos_items = [] if val_mat is None else pos_items(val_mat.getrow(user_idx))
        train_pos_items = pos_items(train_mat.getrow(user_idx)) if user_idx < train_mat.shape[0] else []
        u_gt_neg_mask = np.ones(test_set.num_items, dtype='int')
        u_gt_neg_mask[test_pos_items + val_pos_items + train_pos_items] = 0
        if exclude_unknowns:
            u_gt_pos_mask = u_gt_pos_mask[:train_set.num_items]
            u_gt_neg_mask = u_gt_neg_mask[:train_set.num_items]
        item_indices = np.nonzero(u_gt_pos_mask + u_gt_neg_mask)[0]
        u_gt_pos_items = np.nonzero(u_gt_pos_mask)[0]
        u_gt_neg_items = np.nonzero(u_gt_neg_mask)[0]
        item_rank, item_scores = model.rank(user_idx=user_idx, item_indices=item_indices, k=max_k)
        for i, mt in enumerate(metrics):
            mt_score = mt.compute(gt_pos=u_gt_pos_items, gt_neg=u_gt_neg_items, pd_rank=item_rank, pd_scores=item_scores, item_indices=item_indices)
            user_results[i][user_idx] = mt_score
    if not any(user_results):
        warnings.warn('No users with positive test items; metrics are undefined (NaN).',
                      RuntimeWarning, stacklevel=2)
    for scores in user_results:
        avg_results.append(sum(scores.values()) / len(scores) if scores else float('nan'))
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
        verbose=False,  # Bật để in thông tin và tiến trình chạy.
        **kwargs,  # Tùy chọn bổ sung: ánh xạ ID global_uid_map, global_iid_map.
    ):
        self.data = data
        self.fmt = fmt
        self.train_set = None
        self.test_set = None
        self.val_set = None
        self.rating_threshold = rating_threshold
        self.exclude_unknowns = exclude_unknowns
        self.verbose = verbose
        self.seed = seed
        self.rng = get_rng(seed)
        self.global_uid_map = kwargs.get('global_uid_map', OrderedDict())
        self.global_iid_map = kwargs.get('global_iid_map', OrderedDict())
        if verbose:
            print('rating_threshold = {:.1f}'.format(rating_threshold))
            print('exclude_unknowns = {}'.format(exclude_unknowns))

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
        if isinstance(metrics, dict):
            if metrics.get('rating'):
                raise ValueError('Only ranking metrics are supported')
            metrics = metrics.get('ranking', [])
        if not isinstance(metrics, list):
            raise ValueError('Metrics must be a list or a dictionary with a ranking list')
        ranking_metrics = []
        for metric in metrics:
            if not isinstance(metric, RankingMetric):
                raise ValueError('Every metric must inherit from recsys.metrics.RankingMetric')
            if hasattr(metric.k, '__len__'):
                ranking_metrics.extend((metric.__class__(k=k) for k in sorted(set(metric.k))))
            else:
                ranking_metrics.append(metric)
        return sorted(ranking_metrics, key=lambda metric: metric.name)

    def _build_datasets(
        self,
        train_data,  # Các tương tác train chưa chuyển thành Dataset.
        test_data,  # Các tương tác test chưa chuyển thành Dataset.
        val_data=None,  # Các tương tác validation; None nếu không sử dụng.
    ):

        # Tạo các dataset dùng chung ánh xạ ID từ train, test và validation.
        self.train_set = Dataset.build(data=train_data, fmt=self.fmt, global_uid_map=self.global_uid_map, global_iid_map=self.global_iid_map, seed=self.seed, exclude_unknowns=False)
        if self.verbose:
            print('---')
            print('Training data:')
            print('Number of users = {}'.format(self.train_set.num_users))
            print('Number of items = {}'.format(self.train_set.num_items))
            print('Number of ratings = {}'.format(self.train_set.num_ratings))
            print('Max rating = {:.1f}'.format(self.train_set.max_rating))
            print('Min rating = {:.1f}'.format(self.train_set.min_rating))
            print('Global mean = {:.1f}'.format(self.train_set.global_mean))
        self.test_set = Dataset.build(data=test_data, fmt=self.fmt, global_uid_map=self.global_uid_map, global_iid_map=self.global_iid_map, seed=self.seed, exclude_unknowns=self.exclude_unknowns)
        if self.verbose:
            print('---')
            print('Test data:')
            print('Number of users = {}'.format(len(self.test_set.uid_map)))
            print('Number of items = {}'.format(len(self.test_set.iid_map)))
            print('Number of ratings = {}'.format(self.test_set.num_ratings))
            print('Number of unknown users = {}'.format(self.test_set.num_users - self.train_set.num_users))
            print('Number of unknown items = {}'.format(self.test_set.num_items - self.train_set.num_items))
        if val_data is not None and len(val_data) > 0:
            self.val_set = Dataset.build(data=val_data, fmt=self.fmt, global_uid_map=self.global_uid_map, global_iid_map=self.global_iid_map, seed=self.seed, exclude_unknowns=self.exclude_unknowns)
            if self.verbose:
                print('---')
                print('Validation data:')
                print('Number of users = {}'.format(len(self.val_set.uid_map)))
                print('Number of items = {}'.format(len(self.val_set.iid_map)))
                print('Number of ratings = {}'.format(self.val_set.num_ratings))
        if self.verbose:
            print('---')
            print('Total users = {}'.format(self.total_users))
            print('Total items = {}'.format(self.total_items))

    def build(
        self,
        train_data,  # Các tương tác train chưa chuyển thành Dataset.
        test_data,  # Các tương tác test chưa chuyển thành Dataset.
        val_data=None,  # Các tương tác validation; None nếu không sử dụng.
    ):
        if train_data is None or len(train_data) == 0:
            raise ValueError('train_data is required but None or empty!')
        if test_data is None or len(test_data) == 0:
            raise ValueError('test_data is required but None or empty!')
        self.val_set = None
        self.global_uid_map.clear()
        self.global_iid_map.clear()
        self._build_datasets(train_data, test_data, val_data)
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
        verbose,  # Bật để in thông tin và tiến trình chạy.
    ):
        """Tính các metric và đóng gói kết quả của một model."""
        metric_avg_results = OrderedDict()
        metric_user_results = OrderedDict()
        avg_results, user_results = ranking_eval(model=model, metrics=ranking_metrics, train_set=train_set, test_set=test_set, val_set=val_set, rating_threshold=rating_threshold, exclude_unknowns=exclude_unknowns, verbose=verbose)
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
        self._reset()
        if self.verbose:
            print('\n[{}] Training started!'.format(model.name))
        start = time.time()
        model.fit(self.train_set, self.val_set)
        train_time = time.time() - start
        if self.verbose:
            print('\n[{}] Evaluation started!'.format(model.name))
        ranking_metrics = self.organize_metrics(metrics)
        start = time.time()
        model.transform(self.test_set)
        test_result = self.eval(model=model, train_set=self.train_set, test_set=self.test_set, val_set=self.val_set, rating_threshold=self.rating_threshold, exclude_unknowns=self.exclude_unknowns, ranking_metrics=ranking_metrics, verbose=self.verbose)
        test_time = time.time() - start
        test_result.metric_avg_results['Train (s)'] = train_time
        test_result.metric_avg_results['Test (s)'] = test_time
        val_result = None
        if show_validation and self.val_set is not None:
            start = time.time()
            model.transform(self.val_set)
            val_result = self.eval(model=model, train_set=self.train_set, test_set=self.val_set, val_set=None, rating_threshold=self.rating_threshold, exclude_unknowns=self.exclude_unknowns, ranking_metrics=ranking_metrics, verbose=self.verbose)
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
        verbose=False,  # Bật để in thông tin và tiến trình chạy.
        **kwargs,  # Tùy chọn bổ sung: ánh xạ ID global_uid_map, global_iid_map.
    ):
        """Tạo phương pháp đánh giá từ dữ liệu đã chia sẵn."""
        method = cls(fmt=fmt, rating_threshold=rating_threshold, exclude_unknowns=exclude_unknowns, seed=seed, verbose=verbose, **kwargs)
        return method.build(train_data=train_data, test_data=test_data, val_data=val_data)
