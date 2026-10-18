# Movie Recommendation System

Course project for Object-Oriented Programming (CS10003), HCMUS.

This folder is the clean implementation based on the earlier `oop_project_9h53`
project. Its module layout follows the relevant parts of Cornac: data readers,
dataset helpers, models, metrics, evaluation methods, and experiment orchestration.
The Cornac project is used as an architectural reference; this project contains
its own smaller implementations.

## Project layout

```text
9h53/
├── data/                 # Readers and input validation
├── datasets/             # MovieLens loader and bundled dataset
│   └── data/             # ratings.csv, movies.csv, tags.csv, links.csv
├── eval_methods/         # Train/test splitting
├── experiment/           # End-to-end evaluation orchestration
├── metrics/              # Rating prediction metrics
├── models/               # Recommendation algorithms
├── exception.py          # Project exceptions
└── main.py               # Runnable example
```

## Run

From this directory, run:

```bash
python main.py
```

The example loads MovieLens `ml-latest-small`, evaluates an item-average-rating
baseline with a seeded 80/20 split, and prints MAE and RMSE.

To load feedback in Python:

```python
from datasets import load_feedback

ratings = load_feedback(fmt="UIR")  # (user_id, movie_id, rating)
ratings_with_time = load_feedback(fmt="UIRT")
```

The reader also accepts a separator for headerless files:

```python
from data import Reader

ratings = Reader().read("path/to/u.data", fmt="UIRT", sep="\t")
```

`PopularityRecommender` implements the model hooks expected by the team's
Cornac-based evaluation layer (`fit`, `transform`, and `rank`). For example,
when the teammate's `recsys` package is available on `PYTHONPATH`, its
`RatioSplit` and `Experiment` can consume the tuples returned by
`load_feedback()` and this recommender.

The dataset's license and citation information are in
[`datasets/data/README.txt`](datasets/data/README.txt).
