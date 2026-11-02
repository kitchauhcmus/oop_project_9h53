# Recommendation System Project

Oriented Object Programming - CS10003 - Theory class project

9h53 Team from 25TNT1 HCMUS and contribution:
- Nguyễn Xuân Hoàng -- 25122021 -- Leader, Recommendation System
- Nguyễn Châu Tuấn Kiệt -- 25122026 -- Evaluation Layer
- Đặng Lê Hưng Thịnh -- 25122042 -- Data Layer
- Ngô Phạm Hồng Thức -- 25122044 -- Recommendation Models
## Project structure

```text
oop_project_9h53/
├── recsys/
│   ├── data/              # Interaction datasets, readers, and persistence
│   ├── datasets/          # Built-in dataset loaders, including MovieLens
│   ├── eval_methods/      # Train/test splitting and evaluation workflows
│   ├── experiment/        # Experiment execution and result export
│   ├── metrics/           # Ranking metrics such as AUC, NDCG, and Recall
│   ├── models/            # Base recommender, popularity, KNN, and MF models
│   ├── serving/           # FastAPI recommendation service and its guide
│   ├── utils/             # Shared helpers, caching, and downloads
│   └── exceptions.py      # Project-specific exception classes
├── tests/
│   ├── dataset/           # Dataset and MovieLens tests
│   ├── eval_methods/      # Evaluation method tests
│   ├── experiment/        # Experiment and export tests
│   ├── metrics/           # Metric tests
│   ├── models/            # Recommender model tests
│   ├── serving/           # API endpoint tests
│   └── fixtures/          # Shared test data
├── examples/              # Examples to use function/ classes
├── data/                  # Local datasets, saved models, feedback, and results
├── main.py                # Example experiment entry point
├── requirements.txt       # Runtime dependencies
├── requirements-test.txt  # Test dependencies
└── README.md              # Project documentation
```
