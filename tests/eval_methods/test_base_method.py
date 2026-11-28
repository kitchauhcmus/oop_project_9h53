from pathlib import Path
import unittest
import math
from recsys.eval_methods import BaseMethod
from recsys.data import Dataset, Reader
from recsys.metrics import NDCG, AUC, Recall, MAE, MSE, RMSE
from recsys.models import GlobalAvgRecommender, MatrixFactorization, PopularityRecommender
from recsys.exceptions import EvaluationDataError

class TestBaseMethod(unittest.TestCase):

    def test_init(self):
        # Kiểm tra cấu hình mặc định của BaseMethod.
        bm = BaseMethod(None)
        self.assertTrue(bm.exclude_unknowns)
        self.assertEqual(bm.rating_threshold, 1.0)

    def test_trainset_none(self):
        # Thử đánh giá khi chưa có tập train.
        bm = BaseMethod(None)
        with self.assertRaises(ValueError):
            bm.evaluate(None, {}, False)


    def test_testset_none(self):
        # Thử đánh giá khi chưa có tập test.
        bm = BaseMethod(None)
        bm.train_set = Dataset.from_uir(data=Reader().read(str(Path(__file__).resolve().parents[1] / 'fixtures' / 'data.txt')))
        with self.assertRaises(ValueError):
            bm.evaluate(None, {}, False)


    def test_from_splits(self):
        # Kiểm tra tạo dataset từ các tập chia sẵn và xử lý tập thiếu hoặc rỗng.
        data = Reader().read(str(Path(__file__).resolve().parents[1] / 'fixtures' / 'data.txt'))
        with self.assertRaises(ValueError):
            BaseMethod.from_splits(train_data=None, test_data=None)

        with self.assertRaises(ValueError):
            BaseMethod.from_splits(train_data=data, test_data=None)

        with self.assertRaises(ValueError):
            BaseMethod.from_splits(train_data=data, test_data=[], exclude_unknowns=True)

        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:])
        self.assertEqual(bm.total_users, 10)
        self.assertEqual(bm.total_items, 10)
        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:], val_data=[(data[0][0], data[1][1], 5.0)])
        self.assertEqual(bm.total_users, 10)
        self.assertEqual(bm.total_items, 10)

    def test_overlapping_splits(self):
        train = [('u', 'a', 5)]
        test = [('u', 'b', 5)]
        for train_rows, test_rows, val_rows in (
            (train, [('u', 'a', 1)], None),
            (train, test, [('u', 'a', 1)]),
            (train, test, [('u', 'b', 1)]),
        ):
            with self.subTest(validation=val_rows):
                with self.assertRaisesRegex(ValueError, 'overlapping'):
                    BaseMethod.from_splits(train_data=train_rows, test_data=test_rows, val_data=val_rows)

    def test_failed_rebuild_preserves_datasets(self):
        train = [('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 5)]
        method = BaseMethod.from_splits(
            train, [('u', 'b', 5)], [('u', 'c', 5)], exclude_unknowns=True,
        )
        original = (method.train_set, method.test_set, method.val_set)
        old_maps = (dict(method.global_uid_map), dict(method.global_iid_map))
        for new_train, new_test, new_val in (
            ([('x', 'z', 5)], [('unknown', 'new', 5)], None),
            (train, [('u', 'b', 5)], [('unknown', 'new', 5)]),
        ):
            with self.subTest(validation=new_val):
                with self.assertRaisesRegex(ValueError, 'empty after filtering'):
                    method.build_datasets(new_train, new_test, new_val)
                for actual, expected in zip((method.train_set, method.test_set, method.val_set), original):
                    self.assertIs(actual, expected)
                self.assertEqual(dict(method.global_uid_map), old_maps[0])
                self.assertEqual(dict(method.global_iid_map), old_maps[1])
                result, _ = method.evaluate(PopularityRecommender(), [Recall(2)])
                self.assertEqual(result.metric_avg_results['Recall@2'], 1.0)

    def test_unknown_evaluation_ids_do_not_mutate_training_maps(self):
        method = BaseMethod.from_splits(
            train_data=[('known-user', 'known-item', 5)],
            test_data=[('test-user', 'test-item', 5)],
            val_data=[('validation-user', 'validation-item', 5)],
            exclude_unknowns=False,
        )

        self.assertEqual(method.train_set.num_users, 1)
        self.assertEqual(method.train_set.num_items, 1)
        self.assertEqual(list(method.train_set.uid_map), ['known-user'])
        self.assertEqual(list(method.train_set.iid_map), ['known-item'])
        self.assertIsNot(method.train_set.uid_map, method.test_set.uid_map)
        self.assertIsNot(method.train_set.uid_map, method.val_set.uid_map)
        for dataset in (method.train_set, method.test_set, method.val_set):
            self.assertEqual(dataset.num_users, len(dataset.uid_map))
            self.assertEqual(dataset.num_items, len(dataset.iid_map))
        self.assertEqual(method.total_users, 3)
        self.assertEqual(method.total_items, 3)

    def test_unknown_evaluation_ids_raise_a_specific_data_error(self):
        train = [('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 4)]
        for row in [('unknown', 'b', 5), ('u', 'unknown', 5)]:
            with self.subTest(row=row):
                method = BaseMethod.from_splits(train, [row], exclude_unknowns=False)
                with self.assertRaisesRegex(EvaluationDataError, 'not present in training'):
                    method.evaluate(PopularityRecommender(), [Recall(1)])

    def test_organize_metrics(self):
        # Kiểm tra tách các giá trị K, bỏ trùng, sắp xếp metric và từ chối loại không hợp lệ.
        ranking_metrics = BaseMethod.organize_metrics([NDCG(), AUC()])
        self.assertEqual(len(ranking_metrics), 2)
        expanded = BaseMethod.organize_metrics([Recall([3, 1, 3]), AUC()])
        self.assertEqual([metric.name for metric in expanded], ['AUC', 'Recall@1', 'Recall@3'])
        for invalid in ([object()], {'rating': [object()]}, {'ranking': [object()]}):
            with self.assertRaises(ValueError):
                BaseMethod.organize_metrics(invalid)
        with self.assertRaises(ValueError):
            BaseMethod.organize_metrics(None)


    def test_evaluate(self):
        # Kiểm tra luồng huấn luyện và đánh giá MF bằng NDCG chạy được.
        bm = BaseMethod.from_splits(
            train_data=[('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 4)],
            test_data=[('u', 'b', 5)], exclude_unknowns=True,
        )
        model = MatrixFactorization(k_factors=1, n_epochs=1)
        result = bm.evaluate(model, metrics=[NDCG()])
        result.__str__()
    def test_no_positives(self):
        # Không có positive: trả điểm không xác định, không chia cho 0 hay giả điểm 0.
        train = [('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 5)]
        method = BaseMethod.from_splits(train_data=train, test_data=[('u', 'b', 1)],
                                       rating_threshold=4, exclude_unknowns=True)
        with self.assertWarnsRegex(RuntimeWarning, 'No users'):
            result, validation = method.evaluate(PopularityRecommender(), [AUC(), NDCG(2), Recall(2)])
        self.assertIsNone(validation)
        for name in ('AUC', 'NDCG@2', 'Recall@2'):
            self.assertTrue(math.isnan(result.metric_avg_results[name]))
            self.assertEqual(result.metric_user_results[name], {})

    def test_rebuild_validation(self):
        # Cả None và danh sách rỗng phải bỏ validation từ lần build trước.
        train = [('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 5)]
        test = [('u', 'b', 5)]
        for validation in (None, []):
            with self.subTest(validation=validation):
                method = BaseMethod.from_splits(train_data=train, test_data=test,
                                               val_data=[('u', 'c', 5)], rating_threshold=4)
                self.assertIsNotNone(method.val_set)
                method.build_datasets(train_data=train, test_data=test, val_data=validation)
                self.assertIsNone(method.val_set)
                result, val_result = method.evaluate(PopularityRecommender(), [Recall(2)])
                self.assertIsNone(val_result)
                self.assertEqual(result.metric_avg_results['Recall@2'], 1.0)

    def test_rating_only_accepts_a_model_with_scalar_scores(self):
        class ScalarModel:
            name = 'ScalarModel'

            def fit(self, train_set, val_set):
                self.mean = train_set.global_mean

            def score(self, user_idx, item_idx):
                return self.mean

        method = BaseMethod.from_splits([('u', 'a', 3), ('v', 'b', 3)], [('u', 'b', 1)])
        result, _ = method.evaluate(ScalarModel(), [MAE()])
        self.assertEqual(result.metric_avg_results['MAE'], 2)

    def test_mixed_metrics_with_validation(self):
        method = BaseMethod.from_splits(
            [('u', 'a', 3), ('v', 'b', 3), ('v', 'c', 3), ('w', 'd', 3)],
            [('u', 'b', 1), ('u', 'c', 5), ('v', 'a', 4)],
            [('u', 'd', 2)], rating_threshold=2, exclude_unknowns=True,
        )
        result, validation = method.evaluate(GlobalAvgRecommender(), [RMSE(), MSE(), MAE(), Recall(2)])
        self.assertAlmostEqual(result.metric_avg_results['RMSE'], math.sqrt(3))
        self.assertAlmostEqual(result.metric_avg_results['MSE'], 3)
        self.assertAlmostEqual(result.metric_avg_results['MAE'], 5 / 3)
        self.assertIn('Recall@2', result.metric_avg_results)
        self.assertEqual(result.metric_user_results['RMSE'], {0: 2, 1: 1})
        self.assertEqual(validation.metric_avg_results['MAE'], 1)


if __name__ == '__main__':
    unittest.main()
