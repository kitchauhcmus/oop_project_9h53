import unittest
import numpy as np
from recsys.metrics.ranking import RankingMetric
from recsys.metrics import NDCG
from recsys.metrics import Recall
from recsys.metrics import AUC

class TestRanking(unittest.TestCase):

    def test_ranking_metric(self):
        # Kiểm tra lớp trừu tượng bắt buộc lớp con cài compute và giữ các thuộc tính mặc định.
        with self.assertRaises(TypeError):
            RankingMetric()

        class MissingCompute(RankingMetric):
            pass
        with self.assertRaises(TypeError):
            MissingCompute()

        class ConstantMetric(RankingMetric):

            def compute(self, **kwargs):
                return 1.0
        metric = ConstantMetric()
        self.assertEqual(metric.type, 'ranking')
        self.assertIsNone(metric.name)
        self.assertEqual(metric.k, -1)
        self.assertEqual(metric.compute(), 1.0)

    def test_invalid_k(self):
        for cls in (Recall, NDCG):
            for k in (0, -2, 1.5, True, '10', [], [1, 2.5], [True], np.array([[1, 2]])):
                with self.subTest(metric=cls.__name__, k=k):
                    with self.assertRaises(ValueError):
                        cls(k)
            self.assertEqual(cls(np.int64(2)).k, 2)
            self.assertEqual(cls([1, 3]).k, [1, 3])

    def test_ndcg(self):
        # Kiểm tra điểm NDCG theo thứ hạng, trên toàn danh sách và Top-K.
        ndcg = NDCG()
        self.assertEqual(ndcg.type, 'ranking')
        self.assertEqual(ndcg.name, 'NDCG@-1')
        self.assertEqual(1, ndcg.compute(gt_pos=np.asarray([0]), pd_rank=np.asarray([0])))
        gt_pos = np.asarray([0, 2])
        pd_rank = np.asarray([0, 2, 1])
        self.assertEqual(1, ndcg.compute(gt_pos, pd_rank))
        ndcg_2 = NDCG(k=2)
        self.assertEqual(ndcg_2.k, 2)
        gt_pos = np.asarray([2])
        pd_rank = np.asarray([1, 2, 0])
        self.assertEqual(0.63, float('{:.2f}'.format(ndcg_2.compute(gt_pos, pd_rank))))

    def test_recall(self):
        # Kiểm tra điểm Recall trên toàn danh sách và khi giới hạn Top-K.
        rec = Recall()
        self.assertEqual(rec.type, 'ranking')
        self.assertEqual(rec.name, 'Recall@-1')
        self.assertEqual(1, rec.compute(np.asarray([0]), np.asarray([0])))
        gt_pos = np.asarray([0, 2])
        pd_rank = np.asarray([0, 2, 1])
        self.assertEqual(1, rec.compute(gt_pos, pd_rank))
        gt_pos = np.asarray([2])
        pd_rank = np.asarray([1, 2, 0])
        self.assertEqual(1, rec.compute(gt_pos, pd_rank))
        rec_2 = Recall(k=2)
        self.assertEqual(rec_2.k, 2)
        gt_pos = np.asarray([2])
        pd_rank = np.asarray([1, 2, 0])
        self.assertEqual(1, rec_2.compute(gt_pos, pd_rank))

    def test_auc_without_comparable_pairs(self):
        for positives, negatives in (([], [0]), ([0], []), ([], [])):
            with self.subTest(positives=positives, negatives=negatives):
                with np.errstate(invalid='raise', divide='raise'):
                    value = AUC().compute(
                        item_indices=np.array([0]), pd_scores=np.array([1.0]),
                        gt_pos=np.array(positives), gt_neg=np.array(negatives),
                    )
                self.assertTrue(np.isnan(value))

    def test_auc(self):
        # Kiểm tra AUC với các điểm dự đoán mẫu và tập negative được chỉ định.
        auc = AUC()
        self.assertEqual(auc.type, 'ranking')
        self.assertEqual(auc.name, 'AUC')
        item_indices = np.arange(4)
        gt_pos = np.array([2, 3])
        pd_scores = np.array([0.1, 0.4, 0.35, 0.8])
        auc_score = auc.compute(item_indices, pd_scores, gt_pos)
        self.assertEqual(0.75, auc_score)
        item_indices = np.arange(4)
        gt_pos = np.array([1, 3])
        pd_scores = np.array([0.1, 0.4, 0.35, 0.8])
        auc_score = auc.compute(item_indices, pd_scores, gt_pos)
        self.assertEqual(1.0, auc_score)
        gt_pos = np.array([2])
        gt_neg = np.array([1, 1, 0, 0])
        pd_scores = np.array([0.1, 0.4, 0.35, 0.8])
        auc_score = auc.compute(item_indices, pd_scores, gt_pos, gt_neg)
        self.assertEqual(0.5, auc_score)

    def test_auc_optional_tie_weight(self):
        candidates = [0, 1, 2]
        scores = [0.5, 0.5, 0.2]
        self.assertEqual(AUC().compute(candidates, scores, [0]), 0.5)
        self.assertEqual(AUC(tie_weight=0.5).compute(candidates, scores, [0]), 0.75)
        for weight in (-0.1, 1.1, '0.5', np.nan):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                AUC(tie_weight=weight)


if __name__ == '__main__':
    unittest.main()
