"""Shared candidate ranking for basket evaluators."""

import warnings

import numpy as np

from ..exceptions import EvaluationDataError, UnknownEntityError
from ..experiment.result import Result
from ..models.base import BaseRecommender


class BasketRanking:
    def __init__(self, model, train_set, rank_method, anonymous_users):
        self.model = model
        self.train_set = train_set
        self.anonymous_users = anonymous_users
        rank_context = getattr(model, rank_method, None)
        base_rank = getattr(BaseRecommender, rank_method, None)
        self.rank_context = None
        if callable(rank_context) and getattr(rank_context, '__func__', rank_context) is not base_rank:
            self.rank_context = rank_context
        self._fallback_scores = None
        self._fallback_rank = None

    def rank(self, user, candidates, context):
        known_user = user < self.train_set.num_users
        known_items = candidates < self.train_set.num_items
        known_candidates = candidates[known_items]
        if self.rank_context is not None:
            try:
                ranked, scores = self.rank_context(
                    None if self.anonymous_users and not known_user else user,
                    known_candidates,
                    *context,
                )
            except UnknownEntityError as error:
                if not known_user and not self.anonymous_users:
                    raise EvaluationDataError(
                        f'{self.model.name} requires users in training for basket ranking. '
                        "Use split_by='basket'."
                    ) from error
                raise
        else:
            try:
                ranked, scores = self.model.rank(user_idx=user, item_indices=known_candidates)
            except UnknownEntityError:
                if known_user:
                    raise
                ranked, scores = self._rank_new_user(known_candidates)

        if known_items.all():
            return ranked, scores
        all_scores = np.full(len(candidates), -np.inf)
        all_scores[known_items] = scores
        return np.concatenate((ranked, candidates[~known_items])), all_scores

    def _rank_new_user(self, candidates):
        if self._fallback_scores is None:
            scores = np.full(self.train_set.num_items, self.train_set.global_mean)
            recommend_popular = getattr(self.model, 'recommend_popular', None)
            if callable(recommend_popular):
                for item, score in recommend_popular(top_k=self.train_set.num_items):
                    scores[self.train_set.iid_map[item]] = score
            self._fallback_scores = scores
            self._fallback_rank = np.argsort(scores)[::-1]

        if len(candidates) == len(self._fallback_scores):
            return self._fallback_rank, self._fallback_scores
        scores = self._fallback_scores[candidates]
        return candidates[np.argsort(scores)[::-1]], scores


def evaluate_baskets(model, train_set, metrics, queries, rank_method, anonymous_users):
    if not metrics:
        return Result(model.name, {}, {})

    ranking = BasketRanking(model, train_set, rank_method, anonymous_users)
    per_user = {metric.name: {} for metric in metrics}
    for user, candidates, target, context in queries:
        ranked, scores = ranking.rank(user, candidates, context)
        positives = np.asarray(target, dtype=int)
        negatives = candidates[~np.isin(candidates, positives)]
        for metric in metrics:
            per_user[metric.name][user] = metric.compute(
                gt_pos=positives, gt_neg=negatives, pd_rank=ranked,
                pd_scores=scores, item_indices=candidates,
            )
    if not any(per_user.values()):
        warnings.warn('No eligible baskets; metrics are undefined (NaN).',
                      RuntimeWarning, stacklevel=2)
    averages = {
        name: sum(scores.values()) / len(scores) if scores else float('nan')
        for name, scores in per_user.items()
    }
    return Result(model.name, averages, per_user)
