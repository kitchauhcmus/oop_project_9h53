import numpy as np

from .next_basket_evaluation import NextBasketEvaluation


class WithinBasketEvaluation(NextBasketEvaluation):
    """Show the first half of the target basket and rank the remaining items."""

    _rank_method = 'rank_within_basket'
    _anonymous_users = True

    @classmethod
    def _queries(cls, train_set, test_set, val_set, candidates):
        for user, history, basket in cls._basket_histories(train_set, test_set, val_set):
            if len(basket) < 2:
                continue
            middle = len(basket) // 2
            current_basket, hidden = basket[:middle], basket[middle:]
            available = candidates[~np.isin(candidates, current_basket)]
            yield user, available, hidden, (current_basket, history)
