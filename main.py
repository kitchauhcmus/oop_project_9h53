"""Run the MovieLens popularity-baseline example."""

from datasets import load_feedback
from experiment import run_popularity_experiment


def main():
    interactions = load_feedback(fmt="UIR")
    results = run_popularity_experiment(interactions)
    print("MovieLens popularity baseline")
    print(f"Train interactions: {results['train_size']:,}")
    print(f"Test interactions:  {results['test_size']:,}")
    print(f"MAE:  {results['MAE']:.4f}")
    print(f"RMSE: {results['RMSE']:.4f}")


if __name__ == "__main__":
    main()
