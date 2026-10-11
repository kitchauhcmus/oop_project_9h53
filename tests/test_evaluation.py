import random
import unittest
import itertools
from math import log2
from recsys.evaluation import AUC, RecallAtK, NDCGAtK, Interaction as I, RatioSplitter, Evaluator, Experiment, Split


class FixedModel:
    """Model giả phục vụ kiểm thử, không phải thuật toán gợi ý."""
    def fit(self, train):
        self.train = train

    def score(self, user_id, item_ids):
        return {item: {'A': 3, 'B': 2, 'C': 1}.get(item, 0) for item in item_ids}


class MetricTests(unittest.TestCase):
    def test_hand_calculation(self):
        scores = {'A': 5, 'B': 4, 'C': 3, 'D': 2, 'E': 1}
        positives = {'A', 'C', 'E'}
        self.assertAlmostEqual(RecallAtK(3).compute(scores, positives), 2 / 3)
        self.assertAlmostEqual(NDCGAtK(3).compute(scores, positives), 1.5 / (1.5 + 1 / log2(3)))
        self.assertEqual(AUC().compute(scores, positives), 0.5)

    def test_perfect_and_reversed(self):
        for metric in (RecallAtK(1), NDCGAtK(1), AUC()):
            self.assertEqual(metric.compute({'A': 2, 'B': 1}, {'A'}), 1)
            self.assertEqual(metric.compute({'A': 1, 'B': 2}, {'A'}), 0)

    def test_auc_tie_and_undefined(self):
        self.assertEqual(AUC().compute({'A': 1, 'B': 1}, {'A'}), 0.5)
        self.assertIsNone(AUC().compute({'A': 1}, {'A'}))
        for metric in (RecallAtK(), NDCGAtK(), AUC()):
            self.assertIsNone(metric.compute({}, set()))

    def test_large_k_and_deterministic_tie(self):
        self.assertEqual(RecallAtK(100).compute({'A': 1}, {'A'}), 1)
        self.assertEqual(NDCGAtK(100).compute({'A': 1}, {'A'}), 1)
        self.assertEqual(RecallAtK(1).compute({'B': 1, 'A': 1}, {'A'}), 1)

    def test_invalid_inputs(self):
        for k in (0, -1, True, 1.2):
            with self.assertRaises(ValueError):
                RecallAtK(k)
        with self.assertRaises(ValueError):
            AUC().compute({'A': float('nan')}, {'A'})
        with self.assertRaises(ValueError):
            RecallAtK().compute({'A': 1}, {'B'})

    def test_auc_against_pairwise_oracle(self):
        rng = random.Random(3)
        for _ in range(100):
            scores = {str(i): rng.randrange(4) for i in range(8)}
            positives = {'0', '1', '2'}
            pairs = [(scores[p], scores[n]) for p in positives for n in scores.keys() - positives]
            expected = sum(1 if p > n else 0.5 if p == n else 0 for p, n in pairs) / len(pairs)
            self.assertAlmostEqual(AUC().compute(scores, positives), expected)

    def test_auc_exhaustive_small_oracle(self):
        # Oracle liệt kê từng cặp; không dùng cách gom nhóm của triển khai.
        for values in itertools.product((-1, 0, 1), repeat=4):
            scores = dict(zip('ABCD', values))
            for size in (1, 2, 3):
                for selection in itertools.combinations('ABCD', size):
                    positives = set(selection)
                    pairs = [(scores[p], scores[n]) for p in positives for n in set(scores) - positives]
                    expected = sum((p > n) + 0.5 * (p == n) for p, n in pairs) / len(pairs)
                    self.assertAlmostEqual(AUC().compute(scores, positives), expected)

    def test_ndcg_reversed_multiple_positions(self):
        scores = {'D': 4, 'C': 3, 'B': 2, 'A': 1}
        self.assertAlmostEqual(NDCGAtK(4).compute(scores, {'A', 'B'}),
                               (1 / log2(4) + 1 / log2(5)) / (1 + 1 / log2(3)))
        self.assertEqual(RecallAtK(2).compute(scores, {'A', 'B'}), 0)
        self.assertEqual(NDCGAtK(2).compute(scores, {'C', 'D'}), 1)

    def test_metric_input_contracts(self):
        for metric in (RecallAtK(), NDCGAtK(), AUC()):
            for value in ('1', None, True, 1j, float('nan'), float('inf'), -float('inf')):
                with self.subTest(metric=metric.name, value=value), self.assertRaises(ValueError):
                    metric.compute({'A': value}, {'A'})
            for scores, positives in (([('A', 1)], {'A'}), ({'A': 1}, ['A']),
                                      ({1: 1}, {1}), ({'': 1}, {''})):
                with self.assertRaises(ValueError):
                    metric.compute(scores, positives)
            self.assertIsNone(metric.compute({'A': 1}, set()))

    def test_all_top_k_invalid_and_ties(self):
        for cls in (RecallAtK, NDCGAtK):
            for k in (None, '3', 0, -2, False, 1.5):
                with self.assertRaises(ValueError):
                    cls(k)
            self.assertEqual(cls(1).compute({'B': 1, 'A': 1}, {'A'}), 1)
            self.assertEqual(cls(20).compute({'B': 1, 'A': 2}, {'A', 'B'}), 1)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.train = [I('u', 'C', 5), I('v', 'A', 5), I('v', 'B', 3)]
        self.test = [I('u', 'A', 5)]
        self.metrics = [RecallAtK(1), NDCGAtK(1), AUC()]

    def test_split_reproducibility_and_disjointness(self):
        data = [I(str(u), str(i), 4) for u in range(3) for i in range(5)] + [I('solo', 'A', 5)]
        a = RatioSplitter().split(data)
        self.assertEqual(a, RatioSplitter().split(list(reversed(data))))
        self.assertFalse(set(a.train) & set(a.test))
        self.assertEqual(set(data), set(a.train) | set(a.test))
        self.assertEqual({r.user_id for r in data}, {r.user_id for r in a.train})

    def test_invalid_split(self):
        for value in (0, 1, -1, float('nan')):
            with self.assertRaises(ValueError):
                RatioSplitter(value)
        for data in ([], [I('u', 'A', 5), I('u', 'A', 2)], [I('', 'A', 5)]):
            with self.assertRaises(ValueError):
                RatioSplitter().split(data)

    def test_experiment(self):
        result = Experiment(Split(tuple(self.train), tuple(self.test)), self.metrics).run({'fixture': FixedModel()})['fixture']
        self.assertEqual(result.values, {'Recall@1': 1, 'NDCG@1': 1, 'AUC': 1})
        self.assertEqual(result.evaluated_users, {'Recall@1': 1, 'NDCG@1': 1, 'AUC': 1})

    def test_unknown_and_no_positive_counts(self):
        test = self.test + [I('new', 'A', 5), I('v', 'X', 5)]
        result = Evaluator(self.metrics).fit(FixedModel(), self.train).evaluate(test)
        self.assertEqual(result.skipped_unknown_users, 1)
        self.assertEqual(result.excluded_unknown_items, 1)
        self.assertEqual(result.skipped_no_positives, 1)

    def test_training_required_and_overlap(self):
        ev = Evaluator(self.metrics)
        with self.assertRaises(RuntimeError):
            ev.evaluate(self.test)
        ev.fit(FixedModel(), self.train)
        with self.assertRaises(ValueError):
            ev.evaluate(self.train)
        with self.assertRaises(ValueError):
            ev.evaluate([])

    def test_bad_model_and_config(self):
        class BadModel(FixedModel):
            def score(self, user_id, item_ids):
                return {}
        with self.assertRaises(ValueError):
            Evaluator(self.metrics).fit(BadModel(), self.train).evaluate(self.test)
        for metrics in ([], [AUC(), AUC()]):
            with self.assertRaises(ValueError):
                Evaluator(metrics)

    def test_no_evaluable_users_returns_none(self):
        with self.assertWarnsRegex(UserWarning, 'No eligible users'):
            result = Evaluator(self.metrics).fit(FixedModel(), self.train).evaluate([I('u', 'A', 1)])
        self.assertTrue(all(value is None for value in result.values.values()))
        self.assertTrue(all(count == 0 for count in result.evaluated_users.values()))

    def test_sparse_split_reports_all_unknown_without_moving_rows(self):
        data = [I('u', 'A', 5), I('u', 'B', 5), I('v', 'C', 5), I('v', 'D', 5)]
        with self.assertWarnsRegex(UserWarning, 'All 2 test interactions'):
            split = RatioSplitter(seed=123).split(data)
        self.assertEqual((len(split.train), len(split.test)), (2, 2))
        self.assertEqual(set(split.train) | set(split.test), set(data))
        with self.assertWarnsRegex(UserWarning, 'No eligible users'):
            result = Experiment(split, self.metrics).run({'fixture': FixedModel()})['fixture']
        self.assertEqual(result.excluded_unknown_items, 2)
        self.assertEqual(result.skipped_no_positives, 2)
        self.assertEqual(result.total_test_users, 2)
        self.assertEqual(result.values, dict.fromkeys(['Recall@1', 'NDCG@1', 'AUC']))

    def test_singleton_users_produce_clear_error(self):
        with self.assertRaisesRegex(ValueError, 'Empty test'):
            RatioSplitter().split([I('u', 'A', 5), I('v', 'B', 5)])

    def test_split_seed_and_input_preservation(self):
        data = [I(str(u), str(i), 5) for u in range(4) for i in range(10)]
        before = list(data)
        first = RatioSplitter(seed=5).split(data)
        self.assertEqual(first, RatioSplitter(seed=5).split(data))
        self.assertNotEqual(first, RatioSplitter(seed=6).split(data))
        self.assertEqual(data, before)
        self.assertEqual(len(first.test), 8)
        self.assertEqual(len(first.train), 32)

    def test_invalid_data_types_and_values(self):
        bad_data = [None, 'abc', [('u', 'A', 5)], [None], [I('u', '', 5)]]
        bad_data += [[I('u', 'A', value)] for value in (True, None, '5', 1j, float('inf'), float('nan'))]
        for data in bad_data:
            with self.subTest(data=data), self.assertRaises(ValueError):
                Evaluator(self.metrics).fit(FixedModel(), data)
            with self.assertRaises(ValueError):
                RatioSplitter().split(data)

    def test_invalid_configuration_types(self):
        for value in (None, '0.2', True, 1j, float('inf')):
            with self.assertRaises(ValueError):
                RatioSplitter(value)
        for seed in (None, True, '123', 1.2):
            with self.assertRaises(ValueError):
                RatioSplitter(seed=seed)
        for threshold in (None, True, '4', float('nan')):
            with self.assertRaises(ValueError):
                Evaluator(self.metrics, threshold)
        for metrics in (None, [object()], 'AUC'):
            with self.assertRaises(ValueError):
                Evaluator(metrics)

    def test_score_missing_extra_and_wrong_container(self):
        for output in ({'A': 1}, {'A': 1, 'B': 0, 'X': 0}, [('A', 1), ('B', 0)], None):
            class OutputModel(FixedModel):
                def score(self, user_id, item_ids):
                    return output
            with self.subTest(output=output), self.assertRaises(ValueError):
                Evaluator(self.metrics).fit(OutputModel(), self.train).evaluate(self.test)

    def test_invalid_model_scores(self):
        for value in (None, '1', True, 1j, float('nan'), float('inf'), -float('inf')):
            class OutputModel(FixedModel):
                def score(self, user_id, item_ids):
                    return {'A': value, 'B': 0}
            with self.subTest(value=value), self.assertRaises(ValueError):
                Evaluator(self.metrics).fit(OutputModel(), self.train).evaluate(self.test)

    def test_fit_failure_invalidates_previous_model(self):
        error = RuntimeError('fit failed')
        class FailingModel(FixedModel):
            def fit(self, train):
                raise error
        evaluator = Evaluator(self.metrics).fit(FixedModel(), self.train)
        with self.assertRaises(RuntimeError) as caught:
            evaluator.fit(FailingModel(), self.train)
        self.assertIs(caught.exception, error)
        with self.assertRaisesRegex(RuntimeError, 'Call Evaluator.fit'):
            evaluator.evaluate(self.test)

    def test_score_failure_propagates(self):
        error = RuntimeError('score failed')
        class FailingModel(FixedModel):
            def score(self, user_id, item_ids):
                raise error
        with self.assertRaises(RuntimeError) as caught:
            Evaluator(self.metrics).fit(FailingModel(), self.train).evaluate(self.test)
        self.assertIs(caught.exception, error)

    def test_empty_duplicate_and_overlap(self):
        with self.assertRaises(ValueError):
            Evaluator(self.metrics).fit(FixedModel(), [])
        for rows in (self.train + [self.train[0]],):
            with self.assertRaises(ValueError):
                Evaluator(self.metrics).fit(FixedModel(), rows)
        ev = Evaluator(self.metrics).fit(FixedModel(), self.train)
        for rows in ([], self.test * 2, [I('u', 'C', 1)]):
            with self.assertRaises(ValueError):
                ev.evaluate(rows)

    def test_statistics_and_per_metric_denominators(self):
        train = [I('u', 'C', 5), I('v', 'B', 5), I('v', 'C', 5), I('w', 'A', 5)]
        test = [I('u', 'A', 5), I('u', 'X', 5), I('v', 'A', 5),
                I('w', 'B', 1), I('new', 'A', 5), I('new', 'X', 5)]
        result = Evaluator(self.metrics).fit(FixedModel(), train).evaluate(test)
        self.assertEqual(result.values, {'Recall@1': 1, 'NDCG@1': 1, 'AUC': 1})
        self.assertEqual(result.evaluated_users, {'Recall@1': 2, 'NDCG@1': 2, 'AUC': 1})
        self.assertEqual(result.undefined_users, {'Recall@1': 0, 'NDCG@1': 0, 'AUC': 1})
        self.assertEqual((result.total_test_users, result.skipped_unknown_users,
                          result.skipped_no_positives, result.excluded_unknown_items), (4, 1, 1, 2))
        for name in result.values:
            self.assertEqual(result.total_test_users, result.skipped_unknown_users + result.skipped_no_positives
                             + result.undefined_users[name] + result.evaluated_users[name])

    def test_macro_average_and_candidate_exclusion(self):
        class RecordingModel(FixedModel):
            def score(self, user_id, item_ids):
                self.calls.append((user_id, item_ids))
                return super().score(user_id, item_ids)
        model = RecordingModel()
        model.calls = []
        train = [I('u', 'C', 1), I('v', 'C', 5), I('catalog', 'A', 5), I('catalog', 'B', 5)]
        result = Evaluator(self.metrics).fit(model, train).evaluate([I('u', 'A', 4), I('v', 'B', 5)])
        self.assertEqual(result.values, {'Recall@1': 0.5, 'NDCG@1': 0.5, 'AUC': 0.5})
        self.assertEqual(model.calls, [('u', ('A', 'B')), ('v', ('A', 'B'))])

    def test_experiment_snapshots_split_and_reuses_same_data(self):
        split = Split(self.train, self.test)
        self.train.clear()
        self.test.clear()
        first, second = FixedModel(), FixedModel()
        results = Experiment(split, self.metrics).run({'first': first, 'second': second})
        self.assertIs(first.train, second.train)
        self.assertEqual(len(first.train), 3)
        self.assertEqual(results['first'], results['second'])
        self.assertEqual(results['first'].values['Recall@1'], 1)

    def test_experiment_rejects_bad_inputs_before_fit(self):
        for split in (Split((), tuple(self.test)), Split(tuple(self.train), ()),
                      Split(tuple(self.train), (I('u', 'C', 1),)), None):
            with self.assertRaises(ValueError):
                Experiment(split, self.metrics)
        exp = Experiment(Split(self.train, self.test), self.metrics)
        model = FixedModel()
        for models in ({}, [], {'good': model, 'bad': object()}, {'': model}):
            with self.assertRaises(ValueError):
                exp.run(models)
        self.assertFalse(hasattr(model, 'train'))


if __name__ == '__main__':
    unittest.main()
