"""Next-Item experiment using UIRT data, NextItemEvaluation, FPMC, and baseline models."""

import argparse
from pathlib import Path

from recsys.data import Reader
from recsys.datasets import movielens
from recsys.eval_methods import NextItemEvaluation
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Precision, Recall
from recsys.models import (
    BPR,
    FPMC,
    PopularityRecommender,
    UserKNNRecommender,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--variant", default="100K")
    parser.add_argument("--sep", default="\t")
    parser.add_argument("--test-size", type=int, default=1)
    parser.add_argument("--val-size", type=int, default=1)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("data/experiment/next_item"))
    args = parser.parse_args()

    if args.data is not None:
        if not args.data.is_file():
            parser.error(f"Data file not found: {args.data}")
        data = Reader().read(str(args.data), fmt="UIRT", sep=args.sep)
    else:
        data = movielens.load_feedback(fmt="UIRT", variant=args.variant)

    eval_method = NextItemEvaluation(
        data=data,
        test_size=args.test_size,
        val_size=args.val_size,
        fmt="UIRT",
        exclude_unknowns=True,
        seed=args.seed,
    )

    models = [
        PopularityRecommender(),
        UserKNNRecommender(k_neighbors=20),
        BPR(k_factors=10, n_epochs=args.epochs, random_state=args.seed),
        FPMC(k_factors=10, n_epochs=args.epochs, random_state=args.seed),
    ]
    metrics = [AUC(), NDCG(k=args.k), Precision(k=args.k), Recall(k=args.k)]

    experiment = Experiment(
        eval_method=eval_method,
        models=models,
        metrics=metrics,
        save_dir=str(args.output),
    )
    experiment.run()
    return experiment.result


if __name__ == "__main__":
    main()
