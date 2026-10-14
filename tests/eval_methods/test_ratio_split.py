from pathlib import Path
import unittest
import itertools
import random
from recsys.eval_methods import RatioSplit
from cornac.data import Reader
from cornac.models import MF
from recsys.metrics import NDCG, Recall

class TestRatioSplit(unittest.TestCase):

    def setUp(self):
        self.data = Reader().read(str(Path(__file__).resolve().parents[1] / 'fixtures' / 'data.txt'))

    def test_validate_size(self):
        # Kiểm tra đổi tỷ lệ hoặc số lượng thành kích thước train, validation, test và thử giá trị sai.
        train_size, val_size, test_size = RatioSplit.validate_size(0.1, 0.2, 10)
        self.assertEqual(train_size, 7)
        self.assertEqual(val_size, 1)
        self.assertEqual(test_size, 2)
        train_size, val_size, test_size = RatioSplit.validate_size(None, 0.5, 10)
        self.assertEqual(train_size, 5)
        self.assertEqual(val_size, 0)
        self.assertEqual(test_size, 5)
        train_size, val_size, test_size = RatioSplit.validate_size(None, None, 10)
        self.assertEqual(train_size, 10)
        self.assertEqual(val_size, 0)
        self.assertEqual(test_size, 0)
        train_size, val_size, test_size = RatioSplit.validate_size(2, 2, 10)
        self.assertEqual(train_size, 6)
        self.assertEqual(val_size, 2)
        self.assertEqual(test_size, 2)
        with self.assertRaises(ValueError):
            RatioSplit.validate_size(-1, 0.2, 10)

        with self.assertRaises(ValueError):
            RatioSplit.validate_size(1, -0.2, 10)

        with self.assertRaises(ValueError):
            RatioSplit.validate_size(11, 0.2, 10)

        with self.assertRaises(ValueError):
            RatioSplit.validate_size(0, 11, 10)

        with self.assertRaises(ValueError):
            RatioSplit.validate_size(3, 8, 10)


    def test_splits(self):
        # Kiểm tra số bản ghi sau chia theo tỷ lệ và thử trường hợp không tạo được tập hợp lệ.
        with self.assertRaises(ValueError):
            RatioSplit(self.data, test_size=0.1, val_size=0.1, seed=123, verbose=True)

        data = [(u, i, random.randint(1, 5)) for u, i in itertools.product(['u1', 'u2', 'u3', 'u4'], ['i1', 'i2', 'i3', 'i4', 'i5'])]
        ratio_split = RatioSplit(data, test_size=0.1, val_size=0.1, seed=123, verbose=True)
        self.assertTrue(ratio_split.train_size == 16)
        self.assertTrue(ratio_split.test_size == 2)
        self.assertTrue(ratio_split.val_size == 2)

    def test_evaluate(self):
        # Kiểm tra đánh giá MF sau chia ngẫu nhiên, kể cả khi bổ sung tương tác trùng.
        ratio_split = RatioSplit(self.data, exclude_unknowns=False, verbose=True)
        ratio_split.evaluate(MF(), [NDCG(), Recall()])
        ratio_split = RatioSplit(self.data, exclude_unknowns=False, verbose=True)
        ratio_split.evaluate(MF(), [NDCG(), Recall()])
        users = []
        items = []
        for u, i, r in self.data:
            users.append(u)
            items.append(i)
        for u in users:
            for i in items:
                self.data.append((u, i, 5))
        ratio_split = RatioSplit(self.data, exclude_unknowns=False, verbose=True)
        ratio_split.evaluate(MF(), [NDCG(), Recall()])
    def test_empty_test_size(self):
        # Test rỗng phải báo lỗi, không được dùng toàn bộ dữ liệu làm test.
        for test_size in (0, None):
            with self.subTest(test_size=test_size):
                with self.assertRaisesRegex(ValueError, 'at least one test'):
                    RatioSplit(self.data, test_size=test_size, exclude_unknowns=False)

if __name__ == '__main__':
    unittest.main()
