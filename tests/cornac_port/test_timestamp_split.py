import unittest
import itertools
import random
from recsys.eval_methods import TimestampSplit

class TestTimestampSplit(unittest.TestCase):

    def setUp(self):
        random.seed(0)
        users = ['u1', 'u2', 'u3', 'u4', 'u5', 'u6']
        items = ['i1', 'i2', 'i3', 'i4', 'i5', 'i6']
        pairs = list(itertools.product(users, items))
        random.shuffle(pairs)
        self.data = [(u, i, random.randint(1, 5), ts) for ts, (u, i) in enumerate(pairs)]

    def test_split(self):
        # Kiểm tra mốc thời gian và số bản ghi trong ba tập sau chia.
        eval_method = TimestampSplit(self.data, val_timestamp=12, test_timestamp=24, exclude_unknowns=False, verbose=True)
        self.assertEqual(eval_method.val_timestamp, 12)
        self.assertEqual(eval_method.test_timestamp, 24)
        self.assertEqual(eval_method.train_set.num_ratings, 12)
        self.assertEqual(eval_method.val_set.num_ratings, 12)
        self.assertEqual(eval_method.test_set.num_ratings, 12)

    def test_empty_val(self):
        # Kiểm tra validation là None khi không có bản ghi giữa hai mốc.
        eval_method = TimestampSplit(self.data, val_timestamp=11.5, test_timestamp=11.6, exclude_unknowns=False, verbose=True)
        self.assertEqual(eval_method.train_set.num_ratings, 12)
        self.assertIsNone(eval_method.val_set)
        self.assertEqual(eval_method.test_set.num_ratings, 24)

    def test_requires_uirt(self):
        # Kiểm tra từ chối dữ liệu không có cột thời gian.
        uir_data = [(u, i, r) for u, i, r, _ in self.data]
        with self.assertRaises(ValueError):
            TimestampSplit(uir_data, val_timestamp=12, test_timestamp=24, fmt='UIR')

    def test_missing_cutoffs(self):
        # Kiểm tra báo lỗi khi thiếu một trong hai mốc thời gian.
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=None, test_timestamp=24)
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=12, test_timestamp=None)

    def test_invalid_order(self):
        # Kiểm tra báo lỗi khi mốc validation không đứng trước mốc test.
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=24, test_timestamp=12)
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=12, test_timestamp=12)

    def test_empty_train(self):
        # Kiểm tra báo lỗi khi mốc chia làm tập train rỗng.
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=0, test_timestamp=10)

    def test_empty_test(self):
        # Kiểm tra báo lỗi khi mốc chia làm tập test rỗng.
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=10, test_timestamp=100)

    def test_ratio_split(self):
        # Kiểm tra suy ra mốc thời gian và kích thước ba tập từ tỷ lệ chia.
        eval_method = TimestampSplit(self.data, test_size=1 / 3, val_size=1 / 3, exclude_unknowns=False, verbose=True)
        self.assertEqual(eval_method.val_timestamp, 12)
        self.assertEqual(eval_method.test_timestamp, 24)
        self.assertEqual(eval_method.train_set.num_ratings, 12)
        self.assertEqual(eval_method.val_set.num_ratings, 12)
        self.assertEqual(eval_method.test_set.num_ratings, 12)

    def test_ratio_no_val(self):
        # Kiểm tra chia theo tỷ lệ khi không yêu cầu tập validation.
        eval_method = TimestampSplit(self.data, test_size=0.25, exclude_unknowns=False, verbose=True)
        self.assertEqual(eval_method.test_timestamp, 27)
        self.assertEqual(eval_method.val_timestamp, eval_method.test_timestamp)
        self.assertEqual(eval_method.train_set.num_ratings, 27)
        self.assertIsNone(eval_method.val_set)
        self.assertEqual(eval_method.test_set.num_ratings, 9)

    def test_ratio_size_as_count(self):
        # Kiểm tra chọn số bản ghi test cụ thể thay cho tỷ lệ.
        eval_method = TimestampSplit(self.data, test_size=6, exclude_unknowns=False)
        self.assertEqual(eval_method.test_set.num_ratings, 6)
        self.assertEqual(eval_method.train_set.num_ratings, 30)

    def test_ratio_ties_kept_together(self):
        # Kiểm tra các bản ghi cùng thời điểm không bị tách giữa train và test.
        data = [('u{}'.format(idx), 'i{}'.format(idx), 1, ts) for idx, ts in enumerate([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])]
        eval_method = TimestampSplit(data, test_size=0.2, exclude_unknowns=False)
        self.assertEqual(eval_method.test_timestamp, 1)
        self.assertEqual(eval_method.test_set.num_ratings, 5)
        self.assertEqual(eval_method.train_set.num_ratings, 5)

    def test_missing_all_split_args(self):
        # Kiểm tra báo lỗi khi không truyền mốc thời gian hay kích thước chia.
        with self.assertRaises(ValueError):
            TimestampSplit(self.data)

    def test_mixed_args_raise(self):
        # Kiểm tra báo lỗi khi trộn mốc thời gian với kích thước chia.
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=12, test_timestamp=24, test_size=0.2)
        with self.assertRaises(ValueError):
            TimestampSplit(self.data, val_timestamp=12, test_size=0.2)

    def test_ratio_collapsed_val_warns(self):
        # Kiểm tra cảnh báo khi thời điểm trùng nhau làm tập validation rỗng.
        data = [('u{}'.format(idx), 'i{}'.format(idx), 1, ts) for idx, ts in enumerate([0, 0, 1, 1, 1])]
        with self.assertWarns(UserWarning):
            eval_method = TimestampSplit(data, test_size=0.4, val_size=0.2, exclude_unknowns=False)
        self.assertIsNone(eval_method.val_set)
        self.assertEqual(eval_method.test_set.num_ratings, 3)

    def test_ratio_tied_train_boundary(self):
        # Kiểm tra báo lỗi khi mọi thời điểm bằng nhau khiến không thể tạo tập train.
        data = [('u{}'.format(idx), 'i{}'.format(idx), 1, 5) for idx in range(10)]
        with self.assertRaisesRegex(ValueError, 'tied'):
            TimestampSplit(data, test_size=0.2, exclude_unknowns=False)
if __name__ == '__main__':
    unittest.main()
