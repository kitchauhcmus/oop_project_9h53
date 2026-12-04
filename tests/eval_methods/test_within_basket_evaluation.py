from unittest.mock import Mock

import pytest

from recsys.eval_methods import WithinBasketEvaluation
from recsys.experiment import Experiment
from recsys.metrics import Recall
from recsys.models import BasketItemKNN, PopularityRecommender


def test_within_basket_ranks_hidden_items_and_excludes_visible_items(tmp_path, monkeypatch):
    rows = [
        ('u', 'past', 'c', 1), ('u', 'target', 'a', 2), ('u', 'target', 'b', 2),
        ('v', 'first', 'a', 1), ('v', 'first', 'b', 1), ('v', 'second', 'c', 2),
    ]
    method = WithinBasketEvaluation(rows, fmt='UBIT', test_size=1, split_by='user', seed=0)
    model = BasketItemKNN()
    rank = Mock(wraps=model.rank_within_basket)
    monkeypatch.setattr(model, 'rank_within_basket', rank)
    experiment = Experiment(method, [model], [Recall(1)], save_dir=tmp_path)

    result, = experiment.run()

    a, b, c = (method.train_set.iid_map[item] for item in ('a', 'b', 'c'))
    user, candidates, current, history = rank.call_args.args
    assert user is None
    assert set(candidates) == {b, c}
    assert current == (a,)
    assert history == ((c,),)
    assert result.metric_avg_results['Recall@1'] == 1.0


def test_within_basket_skips_single_item_baskets():
    rows = [('u', 'first', 'a'), ('u', 'last', 'a')]
    method = WithinBasketEvaluation(rows, test_size=1)
    with pytest.warns(RuntimeWarning, match='No eligible baskets'):
        result, _ = method.evaluate(PopularityRecommender(), [Recall()])
    assert not result.metric_user_results['Recall@-1']


def test_within_basket_falls_back_to_regular_ranking(monkeypatch):
    rows = [('u', basket, item) for basket in ('first', 'last') for item in ('a', 'b')]
    method = WithinBasketEvaluation(rows, test_size=1)
    model = PopularityRecommender()
    rank = Mock(wraps=model.rank)
    monkeypatch.setattr(model, 'rank', rank)

    result, _ = method.evaluate(model, [Recall(1)])

    assert list(rank.call_args.kwargs['item_indices']) == [method.train_set.iid_map['b']]
    assert result.metric_avg_results['Recall@1'] == 1.0
