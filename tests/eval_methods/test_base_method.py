from pathlib import Path
import unittest
import math
from recsys.eval_methods import BaseMethod
from cornac.data import Dataset, Reader
from recsys.metrics import NDCG, AUC, Recall
from cornac.models import MF, MostPop

class TestBaseMethod(unittest.TestCase):

    def test_init(self):
        # Kiểm tra cấu hình mặc định của BaseMethod.
        bm = BaseMethod(None, verbose=True)
        self.assertTrue(bm.exclude_unknowns)
        self.assertEqual(bm.rating_threshold, 1.0)

    def test_trainset_none(self):
        # Thử đánh giá khi chưa có tập train.
        bm = BaseMethod(None, verbose=True)
        with self.assertRaises(ValueError):
            bm.evaluate(None, {}, False)


    def test_testset_none(self):
        # Thử đánh giá khi chưa có tập test.
        bm = BaseMethod(None, verbose=True)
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
        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:], val_data=[(data[0][0], data[1][1], 5.0)], verbose=True)
        self.assertEqual(bm.total_users, 10)
        self.assertEqual(bm.total_items, 10)

    def test_organize_metrics(self):
        # Kiểm tra tách các giá trị K, bỏ trùng, sắp xếp metric và từ chối loại không hợp lệ.
        ranking_metrics = BaseMethod.organize_metrics([NDCG(), AUC()])
        self.assertEqual(len(ranking_metrics), 2)
        expanded = BaseMethod.organize_metrics({'ranking': [Recall([3, 1, 3]), AUC()]})
        self.assertEqual([metric.name for metric in expanded], ['AUC', 'Recall@1', 'Recall@3'])
        for invalid in ([object()], {'rating': [object()]}, {'ranking': [object()]}):
            with self.assertRaises(ValueError):
                BaseMethod.organize_metrics(invalid)
        with self.assertRaises(ValueError):
            BaseMethod.organize_metrics(None)


    def test_evaluate(self):
        # Kiểm tra luồng huấn luyện và đánh giá MF bằng NDCG chạy được.
        data = Reader().read(str(Path(__file__).resolve().parents[1] / 'fixtures' / 'data.txt'))
        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:])
        model = MF(k=1, max_iter=0)
        result = bm.evaluate(model, metrics=[NDCG()])
        result.__str__()
    def test_no_positives(self):
        # Không có positive: trả điểm không xác định, không chia cho 0 hay giả điểm 0.
        train = [('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 5)]
        method = BaseMethod.from_splits(train_data=train, test_data=[('u', 'b', 1)],
                                       rating_threshold=4, exclude_unknowns=True)
        with self.assertWarnsRegex(RuntimeWarning, 'No users'):
            result, validation = method.evaluate(MostPop(), [AUC(), NDCG(2), Recall(2)])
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
                method.build(train_data=train, test_data=test, val_data=validation)
                self.assertIsNone(method.val_set)
                result, val_result = method.evaluate(MostPop(), [Recall(2)])
                self.assertIsNone(val_result)
                self.assertEqual(result.metric_avg_results['Recall@2'], 1.0)

if __name__ == '__main__':
    unittest.main()
