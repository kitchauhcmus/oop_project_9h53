from recsys.datasets import movielens
from recsys.eval_methods import RatioSplit, TimestampSplit
from recsys.models import PopularityRecommender as PR
from recsys.models import MatrixFactorization as MF
from recsys.models import UserKNNRecommender as UserKNN
from recsys.metrics import AUC, NDCG, Recall
from recsys.experiment import Experiment

# load the built-in MovieLens 100K and split the data based on ratio
ml_100k = movielens.load_feedback()

rs = RatioSplit(data=ml_100k, test_size=0.2, rating_threshold=4.0, seed=123)

# initialize models, here we are comparing: Popularity Recommender, Matrix Factorization, UserKNN Recommender
mf = MF(k_factors=10, n_epochs=100, random_state=42)
pr = PR()
knn = UserKNN(k_neighbors=10)
models = [mf, pr, knn]

# define metrics to evaluate the models
metrics = [Recall(k=10), NDCG(k=10), AUC()]

# run experiment with eval_methods, models and metrics we have defined
experiment = Experiment(eval_method=rs, models=models, metrics=metrics)
experiment.run()
for model in models:
    model.save()