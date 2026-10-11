"""Ví dụ với điểm giả lập để kiểm tra luồng chạy, không phải benchmark mô hình thật."""
from dataclasses import asdict
import json
from recsys.evaluation import Interaction as I, Split, Experiment, RecallAtK, NDCGAtK, AUC


class FixedScoreDemo:
    def fit(self, train):
        pass

    def score(self, user_id, item_ids):
        return {item: {'A': 5, 'B': 4, 'C': 3, 'D': 2, 'E': 1}[item] for item in item_ids}


def main():
    train = tuple([I('demo', 'seen', 5)] + [I('catalog', item, 4) for item in 'ABCDE'])
    test = tuple(I('demo', item, 5) for item in 'ACE')
    results = Experiment(Split(train, test), [RecallAtK(3), NDCGAtK(3), AUC()]).run({'fixed_scores_demo': FixedScoreDemo()})
    print(json.dumps({name: asdict(result) for name, result in results.items()}, indent=2))


if __name__ == '__main__':
    main()
