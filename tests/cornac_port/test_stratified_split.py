import unittest
import itertools
import random
from math import isclose
from recsys.eval_methods import StratifiedSplit
from cornac.data import Reader
from cornac.models import MF
from recsys.metrics import NDCG, Recall

class TestStratifiedSplit(unittest.TestCase):

    def setUp(self):
        self.data = [(u, i, random.randint(1, 5), random.randint(0, 100)) for u, i in itertools.product(['u1', 'u2', 'u3', 'u4', 'u5', 'u6'], ['i1', 'i2', 'i3', 'i4', 'i5', 'i6'])]

    def test_group_by(self):
        # Kiểm tra chia theo nhóm người dùng hoặc item và thử kiểu nhóm không hợp lệ.
        StratifiedSplit(self.data, fmt='UIR', group_by='user', test_size=0.4, verbose=True)
        StratifiedSplit(self.data, fmt='UIR', group_by='item', test_size=0.4, verbose=True)
        try:
            StratifiedSplit(self.data, fmt='UIR', group_by=None, verbose=True)
        except ValueError:
            assert True

    def test_data_fmt(self):
        # Thử chia theo thời gian khi định dạng hoặc dữ liệu thiếu timestamp.
        try:
            StratifiedSplit(self.data, fmt='UIR', chrono=True, verbose=True)
        except ValueError:
            assert True
        try:
            data = Reader().read('./tests/cornac_port/fixtures/data.txt', fmt='UIR', sep='\t')
            StratifiedSplit(data, chrono=True, verbose=True)
        except ValueError:
            assert True

    def test_splits(self):
        # Kiểm tra cấu hình chia theo nhóm, có hoặc không theo thời gian.
        try:
            StratifiedSplit(self.data, fmt='UIRT', chrono=True, test_size=0.1, val_size=0.1, verbose=True)
        except ValueError:
            assert True
        eval_method = StratifiedSplit(self.data, fmt='UIRT', group_by='user', chrono=True, test_size=0.2, val_size=0.2, verbose=True)
        self.assertTrue(isclose(0.2, eval_method.test_size))
        self.assertTrue(isclose(0.2, eval_method.val_size))
        eval_method = StratifiedSplit(self.data, fmt='UIRT', group_by='item', chrono=True, test_size=0.2, val_size=0.2, verbose=True)
        self.assertTrue(isclose(0.2, eval_method.test_size))
        self.assertTrue(isclose(0.2, eval_method.val_size))
        eval_method = StratifiedSplit(self.data, fmt='UIR', group_by='user', chrono=False, test_size=0.2, val_size=0.2, verbose=True)
        self.assertTrue(isclose(0.2, eval_method.test_size))
        self.assertTrue(isclose(0.2, eval_method.val_size))
        eval_method = StratifiedSplit(self.data, fmt='UIR', group_by='item', chrono=False, test_size=0.2, val_size=0.2, verbose=True)
        self.assertTrue(isclose(0.2, eval_method.test_size))
        self.assertTrue(isclose(0.2, eval_method.val_size))
if __name__ == '__main__':
    unittest.main()
