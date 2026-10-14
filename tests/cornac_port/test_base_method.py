import unittest
from recsys.eval_methods import BaseMethod
from cornac.data import Dataset, Reader
from recsys.metrics import NDCG, AUC, Recall
from cornac.models import MF

class TestBaseMethod(unittest.TestCase):

    def test_init(self):
        # Kiểm tra cấu hình mặc định của BaseMethod.
        bm = BaseMethod(None, verbose=True)
        self.assertTrue(bm.exclude_unknowns)
        self.assertEqual(bm.rating_threshold, 1.0)

    def test_trainset_none(self):
        # Thử đánh giá khi chưa có tập train.
        bm = BaseMethod(None, verbose=True)
        try:
            bm.evaluate(None, {}, False)
        except ValueError:
            assert True

    def test_testset_none(self):
        # Thử đánh giá khi chưa có tập test.
        bm = BaseMethod(None, verbose=True)
        bm.train_set = Dataset.from_uir(data=Reader().read('./tests/cornac_port/fixtures/data.txt'))
        try:
            bm.evaluate(None, {}, False)
        except ValueError:
            assert True

    def test_from_splits(self):
        # Kiểm tra tạo dataset từ các tập chia sẵn và xử lý tập thiếu hoặc rỗng.
        data = Reader().read('./tests/cornac_port/fixtures/data.txt')
        try:
            BaseMethod.from_splits(train_data=None, test_data=None)
        except ValueError:
            assert True
        try:
            BaseMethod.from_splits(train_data=data, test_data=None)
        except ValueError:
            assert True
        try:
            BaseMethod.from_splits(train_data=data, test_data=[], exclude_unknowns=True)
        except ValueError:
            assert True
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
        try:
            BaseMethod.organize_metrics(None)
        except ValueError:
            assert True

    def test_evaluate(self):
        # Kiểm tra luồng huấn luyện và đánh giá MF bằng NDCG chạy được.
        data = Reader().read('./tests/cornac_port/fixtures/data.txt')
        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:])
        model = MF(k=1, max_iter=0)
        result = bm.evaluate(model, metrics=[NDCG()])
        result.__str__()
if __name__ == '__main__':
    unittest.main()
