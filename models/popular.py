"""Item-average-rating recommender compatible with the project evaluator."""

from collections import defaultdict


class PopularityRecommender:
    """Rank items by their average observed rating.

    ``fit`` accepts either interaction tuples or a Cornac ``Dataset``. The
    latter enables direct use with the shared project's ``RatioSplit`` and
    ``Experiment`` APIs without making Cornac a runtime import requirement here.
    """

    def __init__(self, min_ratings=1, name="PopularityRecommender", verbose=False):
        if min_ratings < 1:
            raise ValueError("min_ratings must be at least 1")
        self.min_ratings = min_ratings
        self.name = name
        self.verbose = verbose
        self._scores = {}
        self._seen_by_user = defaultdict(set)

    def fit(self, train_data, val_set=None):
        """Fit from interaction tuples or a Cornac-compatible dataset."""
        if hasattr(train_data, "uir_tuple"):
            users, items, ratings = train_data.uir_tuple
            interactions = zip(users, items, ratings)
        else:
            interactions = train_data

        totals, counts = defaultdict(float), defaultdict(int)
        seen = defaultdict(set)
        for row in interactions:
            if len(row) < 3:
                raise ValueError("Each interaction must contain user, item, rating")
            user, item, rating = row[:3]
            rating = float(rating)
            totals[item] += rating
            counts[item] += 1
            seen[user].add(item)
        self._scores = {
            item: totals[item] / counts[item]
            for item in totals
            if counts[item] >= self.min_ratings
        }
        self._seen_by_user = seen
        self.is_fitted = True
        return self

    def transform(self, test_set):
        """Accept the evaluator's transform hook; item scores are precomputed."""
        if not getattr(self, "is_fitted", False):
            raise RuntimeError("Call fit() before transform().")
        return self

    def rank(self, user_idx, item_indices=None, k=-1, **kwargs):
        """Return ``(ranked_item_ids, candidate_scores)`` like Cornac models."""
        if not getattr(self, "is_fitted", False):
            raise RuntimeError("Call fit() before rank().")
        if item_indices is None:
            item_indices = list(self._scores)
        candidates = list(item_indices)
        scores = [self._scores.get(item, 0.0) for item in candidates]
        ranked_positions = sorted(
            range(len(candidates)), key=lambda pos: (-scores[pos], str(candidates[pos]))
        )
        if k is not None and k > 0:
            ranked_positions = ranked_positions[:k]
        ranked_items = [candidates[pos] for pos in ranked_positions]
        try:
            import numpy as np

            return np.asarray(ranked_items), np.asarray(scores, dtype=float)
        except ImportError:
            return ranked_items, scores

    def recommend(self, user, n=10, exclude_seen=True):
        """Return ``(item, score)`` pairs, optionally excluding known items."""
        if not getattr(self, "is_fitted", False):
            raise RuntimeError("Call fit() before recommend().")
        if n < 0:
            raise ValueError("n must be non-negative")
        seen = self._seen_by_user.get(user, set()) if exclude_seen else set()
        ranked = ((item, score) for item, score in self._scores.items() if item not in seen)
        return sorted(ranked, key=lambda pair: (-pair[1], str(pair[0])))[:n]
