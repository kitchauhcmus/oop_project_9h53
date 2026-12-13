"""Experiment on Ta Feng using the UBITJson parser, NextBasketEvaluation, all implemented models, and all applicable metrics."""

import argparse
from pathlib import Path

from recsys.datasets import tafeng
from recsys.eval_methods import NextBasketEvaluation
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Precision, Recall
from recsys.models import (
    BPR,
    GlobalAvgRecommender,
    MatrixFactorization,
    NMF,
    PopularityRecommender,
    UPCF,
    UserKNNRecommender,
)


def build_models(seed=123, n_epochs=20):
    return [
        GlobalAvgRecommender(),
        PopularityRecommender(),
        UPCF(recency=5, popularity_weight=0.5),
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
    # NextBasketEvaluation operates on implicit basket membership and only accepts ranking metrics
    # (rating metrics MAE, MSE, RMSE are intentionally rejected by NextBasketEvaluation).
    return [
        AUC(),
        NDCG(k=k),
        Precision(k=k),
        Recall(k=k),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional local tab-separated Ta Feng basket file. Downloads/caches automatically when omitted.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("data/experiment/tafeng_ubitjson"))
    args = parser.parse_args()

    if args.data is not None and not args.data.is_file():
        parser.error(f"Data file not found: {args.data}")

    data = tafeng.load_basket(fmt="UBITJson", path=args.data)
    if data:
        print(f"Loaded {len(data)} UBITJson rows; sample metadata: {data[0][4]}")

    eval_method = NextBasketEvaluation(
        data=data,
        test_size=args.test_size,
        val_size=args.val_size,
        fmt="UBITJson",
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
