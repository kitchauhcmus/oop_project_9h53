"""Kiểm tra Reader/Dataset của nhóm đi qua luồng Evaluation."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from recsys.data import Dataset, Reader
from recsys.exceptions import DataFormatError
from recsys.eval_methods import BaseMethod, RatioSplit
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import PopularityRecommender


class TestDataIntegration(unittest.TestCase):
    def test_uirt_split(self):
        data = [(str(u), str(i), 5.0, 1000 + u * 5 + i)
                for u in range(4) for i in range(5)]
        method = RatioSplit(data, fmt='UIRT', test_size=0.2, val_size=0.2,
                            seed=123, exclude_unknowns=True)
        timestamps = []
        for dataset in (method.train_set, method.test_set, method.val_set):
            self.assertIsInstance(dataset, Dataset)
            users, items, _ = dataset.uir_tuple
            for u, i, timestamp in zip(users, items, dataset.timestamps):
                expected = 1000 + int(dataset.to_raw_uid(u)) * 5 + int(dataset.to_raw_iid(i))
                self.assertEqual(timestamp, expected)
            timestamps.extend(dataset.timestamps.tolist())
        self.assertEqual(sorted(timestamps), list(range(1000, 1020)))
        result, validation = method.evaluate(
            PopularityRecommender(), [AUC(), NDCG(2), Recall(2)],
        )
        self.assertIsNotNone(validation)
        self.assertTrue(np.isfinite(result.metric_avg_results['Recall@2']))

    def test_csv_reader_to_evaluation(self):
        output = Path(__file__).resolve().parents[2] / 'output'
        output.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            path = Path(tmp) / 'ratings.csv'
            path.write_text('timestamp,rating,movieId,userId\n'
                            '100,5,a,u\n101,5,b,v\n102,4,c,v\n103,5,b,u\n',
                            encoding='utf-8')
            data = Reader().read(path, fmt='UIRT', sep=',')
            self.assertEqual(data[-1], ('u', 'b', 5.0, 103))
            method = BaseMethod.from_splits(data[:-1], data[-1:], fmt='UIRT',
                                            exclude_unknowns=True)
            result, _ = method.evaluate(PopularityRecommender(), [Recall(2)])
            self.assertEqual(result.metric_avg_results['Recall@2'], 1.0)
            path.write_text('userId,movieId,rating\nu,a,invalid\n', encoding='utf-8')
            with self.assertRaises(DataFormatError):
                Reader().read(path, sep=',')
