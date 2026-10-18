"""Small end-to-end evaluation for the popularity baseline."""

from eval_methods import ratio_split
from metrics import mae, rmse
from models import PopularityRecommender


def run_popularity_experiment(interactions, test_size=0.2, seed=42):
    """Fit a popularity model and report rating prediction errors.

    The model predicts each item's mean rating computed from the training set.
    Test items unseen during training fall back to the training-set mean.
    """
    train, test = ratio_split(interactions, test_size=test_size, seed=seed)
    model = PopularityRecommender().fit(train)
    global_mean = sum(row[2] for row in train) / len(train)
    actual, predicted = [], []
    for row in test:
        _, item, rating = row[:3]
        actual.append(rating)
        predicted.append(model._scores.get(item, global_mean))
    return {"train_size": len(train), "test_size": len(test),
            "MAE": mae(actual, predicted), "RMSE": rmse(actual, predicted)}
