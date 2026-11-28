"""Experiment using the UIRT parser, TimestampSplit, all implemented models, and all implemented metrics."""

import argparse
from pathlib import Path

from recsys.data import Reader
from recsys.datasets import movielens
from recsys.eval_methods import TimestampSplit
from recsys.experiment import Experiment
from recsys.metrics import AUC, MAE, MSE, NDCG, Precision, RMSE, Recall
from recsys.models import (
    BPR,
    GlobalAvgRecommender,
    MatrixFactorization,
    NMF,
    PopularityRecommender,
    UserKNNRecommender,
)


def build_models(seed=123, n_epochs=20):
    return [
        GlobalAvgRecommender(),
        PopularityRecommender(),
        UserKNNRecommender(k_neighbors=20),
        MatrixFactorization(
            k_factors=10,
            n_epochs=n_epochs,
            learning_rate=0.01,
            reg=0.02,
            random_state=seed,
        ),
        NMF(k_factors=10, n_epochs=n_epochs, reg=0.02, random_state=seed),
        BPR(k_factors=10, n_epochs=n_epochs, learning_rate=0.01, reg=0.01, random_state=seed),
    ]


def build_metrics(k=10):
    return [
        # Ranking metrics
        AUC(),
        NDCG(k=k),
        Precision(k=k),
        Recall(k=k),
        # Rating metrics
        MAE(),
        MSE(),
        RMSE(),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional local UIRT file. Defaults to MovieLens (variant selected by --variant).",
    )
    parser.add_argument("--variant", default="100K", help="MovieLens variant when --data is omitted.")
    parser.add_argument("--sep", default="\t", help="Delimiter when reading --data.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--rating-threshold", type=float, default=4.0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("data/experiment/uirt_timestamp"))
    args = parser.parse_args()

    if args.data is not None:
        if not args.data.is_file():
            parser.error(f"Data file not found: {args.data}")
        data = Reader().read(str(args.data), fmt="UIRT", sep=args.sep)
    else:
        data = movielens.load_feedback(fmt="UIRT", variant=args.variant)

    eval_method = TimestampSplit(
        data=data,
        test_size=args.test_size,
        val_size=args.val_size,
        fmt="UIRT",
        rating_threshold=args.rating_threshold,
        exclude_unknowns=True,
        seed=args.seed,
    )

    experiment = Experiment(
        eval_method=eval_method,
        models=build_models(seed=args.seed, n_epochs=args.epochs),
        metrics=build_metrics(k=args.k),
        save_dir=str(args.output),
    )
    experiment.run()
    return experiment.result


if __name__ == "__main__":
    main()
