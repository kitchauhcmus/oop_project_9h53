"""Shared candidate ranking for evaluations with interaction history."""

import warnings

import numpy as np

from ..exceptions import EvaluationDataError, UnknownEntityError
from ..experiment.result import Result
from ..models.base import BaseRecommender


class ContextRanking:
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


def evaluate_ranking_queries(model, train_set, metrics, queries, rank_method, anonymous_users,
                             *, empty_message):
    if not metrics:
        return Result(model.name, {}, {})

    ranking = ContextRanking(model, train_set, rank_method, anonymous_users)
    metrics_by_name = {metric.name: metric for metric in metrics}
    per_user = {name: {} for name in metrics_by_name}
    query_counts = {}
    for user, candidates, target, context in queries:
        ranked, scores = ranking.rank(user, candidates, context)
        positives = np.asarray(target, dtype=int)
        negatives = candidates[~np.isin(candidates, positives)]
        query_counts[user] = query_counts.get(user, 0) + 1
        for name, metric in metrics_by_name.items():
            score = metric.compute(
                gt_pos=positives, gt_neg=negatives, pd_rank=ranked,
                pd_scores=scores, item_indices=candidates,
            )
            per_user[name][user] = per_user[name].get(user, 0.0) + score
    if not query_counts:
        warnings.warn(empty_message, RuntimeWarning, stacklevel=2)
    for scores in per_user.values():
        for user in scores:
            scores[user] /= query_counts[user]
    averages = {
        name: sum(scores.values()) / len(scores) if scores else float('nan')
        for name, scores in per_user.items()
    }
    return Result(model.name, averages, per_user)
