"""Đọc MovieLens local, so sánh ba model của nhóm bằng ba metric xếp hạng."""
import argparse
import json
from pathlib import Path
from recsys.data import Reader
from recsys.models import PopularityRecommender, MatrixFactorization, UserKNNRecommender
from recsys.eval_methods import RatioSplit
from recsys.experiment import Experiment, ExperimentResult
from recsys.metrics import Recall, NDCG, AUC

def serialize_result(result):
    # Dùng cùng quy ước JSON null cho điểm không xác định như Experiment.
    return ExperimentResult([result]).to_records()[0]['metrics']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/evaluation'))
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--iterations', type=int, default=25)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f'Data file not found: {args.data}')
    data = Reader().read(str(args.data), fmt='UIRT', sep='\t')
    common = dict(seed=args.seed, rating_threshold=4.0, exclude_unknowns=True)
    method = RatioSplit(data=data, test_size=0.2, val_size=0.1, fmt='UIRT', **common)
    args.output.mkdir(parents=True, exist_ok=True)
    experiment = Experiment(eval_method=method, models=[
        PopularityRecommender(),
        MatrixFactorization(
            k_factors=10,  # Số chiều vector biểu diễn user/item.
            n_epochs=args.iterations,  # Số lượt học trên tập train.
            learning_rate=0.01,  # Bước cập nhật tham số.
            reg=0.02,  # Hệ số điều chuẩn.
            random_state=args.seed,  # Seed khởi tạo và xáo trộn khi học.
        ),
        UserKNNRecommender(k_neighbors=20),
    ], metrics=[Recall(k=10), NDCG(k=10), AUC()], save_dir=str(args.output))
    experiment.run()
    (args.output / 'ratio-results.json').write_text(json.dumps({'method': 'ratio', 'seed': args.seed, 'data': str(args.data.resolve()), 'mf_iterations': args.iterations, 'results': {r.model_name: serialize_result(r) for r in experiment.result}}, indent=2, allow_nan=False), encoding='utf-8')
if __name__ == '__main__':
    main()
