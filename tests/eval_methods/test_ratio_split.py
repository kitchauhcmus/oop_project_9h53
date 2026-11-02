from pathlib import Path
import unittest
import itertools
import random
from recsys.eval_methods import RatioSplit
from recsys.data import Reader
from recsys.models import MatrixFactorization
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


    def test_invalid_split_inputs(self):
        rows = [('u', str(i), 5) for i in range(10)]
        for invalid_data in (None, [], iter(rows), 42):
            with self.subTest(data=invalid_data):
                with self.assertRaisesRegex(ValueError, 'non-empty sized collection'):
                    RatioSplit(invalid_data)
        with self.assertRaisesRegex(ValueError, 'data_size'):
            RatioSplit(rows, data_size=20, exclude_unknowns=False)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            RatioSplit(rows + [('u', '0', 1)], exclude_unknowns=False)
        for invalid in (1.5, float('nan'), float('inf'), True, '2'):
            for val_size, test_size in ((invalid, 2), (0, invalid)):
                with self.subTest(val_size=val_size, test_size=test_size):
                    with self.assertRaises(ValueError):
                        RatioSplit.validate_size(val_size, test_size, 10)

    def test_disjoint_complete_split(self):
        rows = [('u', str(i), 5) for i in range(10)]
        split = RatioSplit(rows, test_size=2, val_size=2, seed=7, exclude_unknowns=False)
        pairs = [set(zip(ds.uir_tuple[0], ds.uir_tuple[1]))
                 for ds in (split.train_set, split.test_set, split.val_set)]
        self.assertEqual([len(part) for part in pairs], [6, 2, 2])
        self.assertEqual(len(set.union(*pairs)), len(rows))
        for left, right in itertools.combinations(pairs, 2):
            self.assertFalse(left & right)

    def test_splits(self):
        # Kiểm tra số bản ghi sau chia theo tỷ lệ và thử trường hợp không tạo được tập hợp lệ.
        with self.assertRaises(ValueError):
            RatioSplit(self.data, test_size=0.1, val_size=0.1, seed=123)

        data = [(u, i, random.randint(1, 5)) for u, i in itertools.product(['u1', 'u2', 'u3', 'u4'], ['i1', 'i2', 'i3', 'i4', 'i5'])]
        ratio_split = RatioSplit(data, test_size=0.1, val_size=0.1, seed=123)
        self.assertTrue(ratio_split.train_size == 16)
        self.assertTrue(ratio_split.test_size == 2)
        self.assertTrue(ratio_split.val_size == 2)

    def test_evaluate(self):
        # Dữ liệu đủ tương tác để user/item của test đã có trong train.
        data = [(u, i, 5) for u, i in itertools.product(range(4), range(5))]
        ratio_split = RatioSplit(data, seed=123, exclude_unknowns=True)
        result, _ = ratio_split.evaluate(
            MatrixFactorization(k_factors=2, n_epochs=1), [NDCG(2), Recall(2)],
        )
        self.assertTrue(result.metric_user_results['Recall@2'])
        self.assertGreaterEqual(result.metric_avg_results['Recall@2'], 0)
        self.assertLessEqual(result.metric_avg_results['Recall@2'], 1)
    def test_empty_test_size(self):
        # Test rỗng phải báo lỗi, không được dùng toàn bộ dữ liệu làm test.
        for test_size in (0, None):
            with self.subTest(test_size=test_size):
                with self.assertRaisesRegex(ValueError, 'at least one test'):
                    RatioSplit(self.data, test_size=test_size, exclude_unknowns=False)

if __name__ == '__main__':
    unittest.main()
