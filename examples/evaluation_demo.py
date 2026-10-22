"""Ví dụ nhỏ dùng PopularityRecommender để kiểm tra luồng đánh giá, không cần tải dữ liệu."""
from recsys.models import PopularityRecommender
from recsys.eval_methods import BaseMethod
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Recall

def main():
    train = [('u1', 'a', 5), ('u1', 'b', 5), ('u2', 'b', 5), ('u2', 'c', 5), ('u3', 'c', 5), ('u3', 'd', 5), ('u4', 'd', 5), ('u4', 'e', 5), ('u5', 'e', 5), ('u5', 'a', 5)]
    test = [('u1', 'c', 5), ('u2', 'd', 5), ('u3', 'e', 5), ('u4', 'a', 5), ('u5', 'b', 5)]
    evaluation = BaseMethod.from_splits(train_data=train, test_data=test, rating_threshold=4, exclude_unknowns=True, seed=123)
    experiment = Experiment(eval_method=evaluation, models=[PopularityRecommender()], metrics=[Recall(k=2), NDCG(k=2), AUC()])
    experiment.run()
    return experiment.result
if __name__ == '__main__':
    main()
