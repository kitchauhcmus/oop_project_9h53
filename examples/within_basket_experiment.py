"""Within-Basket (cart completion) experiment on Ta Feng using WithinBasketEvaluation and BasketItemKNN."""

import argparse
from pathlib import Path

from recsys.datasets import tafeng
from recsys.eval_methods import WithinBasketEvaluation
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Precision, Recall
from recsys.models import BasketItemKNN, PopularityRecommender, UPCF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--fmt", default="UBITJson", choices=["UBI", "UBIT", "UBITJson"])
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("data/experiment/within_basket"))
    args = parser.parse_args()

    if args.data is not None and not args.data.is_file():
        parser.error(f"Data file not found: {args.data}")

    data = tafeng.load_basket(fmt=args.fmt, path=args.data)

    eval_method = WithinBasketEvaluation(
        data=data,
        test_size=args.test_size,
        val_size=args.val_size,
        fmt=args.fmt,
        exclude_unknowns=True,
        seed=args.seed,
    )

    models = [
        PopularityRecommender(),
        UPCF(recency=5, popularity_weight=0.5),
        BasketItemKNN(k_neighbors=50),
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
