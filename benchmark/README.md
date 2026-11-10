# Repository vs. Cornac benchmark

This folder compares the repository's Popularity, UserKNN, and Matrix Factorization models with Cornac's MostPop, UserKNN, and MF. Each framework runs its own `Experiment`, models, evaluator, and metrics on identical training and test interactions.

The current runner uses **MovieLens 100K and 100 MF epochs**. Run all commands below from the **repository root**.

## Folder structure

```text
benchmark/
├── README.md
├── run_benchmark.py           # Run both native Experiment pipelines
├── requirements.txt          # Additional Cornac benchmark dependency
├── selected-run.json         # Pinned run and SHA-256 hashes
├── update_report.py          # Validate selection and generate LaTeX data
├── report/                   # Generated benchmark fragments
└── results/
    └── <UTC-run-id>/
        ├── metadata.json     # Status, configuration, environment, and checks
        ├── results.json      # Full-precision metrics and timings for both sides
        ├── splits.json       # Local only: shared train/test interactions
        ├── numpy-config.txt  # NumPy build and BLAS information
        ├── repo/
        │   ├── table.txt     # Native Experiment result table
        │   ├── stdout.log    # Local only: captured Experiment output
        │   ├── per-user.json # Local only: detailed scores
        │   └── experiment/   # Local only: native JSON/TXT exports
        └── cornac/
            ├── table.txt
            ├── per-user.json # Local only: detailed scores
            ├── <model>/      # Local only: saved model weights and metadata
            └── CornacExp-*.log # Local only: native log
```

Each run creates a new directory such as `20261109T155557_675802Z`. The timestamp is UTC.

New runs record configuration, environment, Git commit/dirty state, dataset hashes, and results. They do not copy repository/Cornac source files or write `source-manifest.json`.

Git keeps only `metadata.json`, `results.json`, `numpy-config.txt`, and each framework's `table.txt` from a run. Splits, per-user scores, model weights, native exports, logs, and any old source snapshots/manifests are ignored. These files remain available locally after running the benchmark but are not included in a fresh clone. The selected-result generator needs only the tracked metadata and aggregate results.


## Set up the environment

Use a separate Python 3.12 environment, matching the recorded benchmark interpreter:

```powershell
py -3.12 -m venv .venv-benchmark
.\.venv-benchmark\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r benchmark/requirements.txt
```

Cornac is required even to display the runner's `--help`, because it is imported when the module starts. The benchmark dependencies are separate from the additional pytest/HTTPX test requirements.

## Selected result

[`selected-run.json`](selected-run.json) pins `20261109T155557_675802Z` and the SHA-256 hashes of its metadata/results. Read the final tables in [repo/table.txt](results/20261109T155557_675802Z/repo/table.txt) and [cornac/table.txt](results/20261109T155557_675802Z/cornac/table.txt), or use [results.json](results/20261109T155557_675802Z/results.json) for full precision. New benchmark runs do not automatically change this selection.

`python benchmark/update_report.py` validates the pinned hashes and regenerates `benchmark/report/` from the selected artifacts. It does not rerun models or compile the submitted PDFs.

## Prepare the dataset

The default input is `data/movielens/100K/u.data`. If it is missing, download and cache MovieLens 100K through the repository loader:

```powershell
python -c "from recsys.datasets import movielens; movielens.load_feedback(variant='100K')"
```

Alternatively, place an existing MovieLens 100K `u.data` file inside the repository. It contains tab-separated user ID, item ID, rating, and timestamp fields. The runner uses the first three fields and does not use timestamps for splitting.

The runner reads a local file; it does not download the dataset itself. A custom `--data` path must resolve inside the repository because its location is recorded relative to the repository root.

## Run the benchmark

With the environment activated:

```powershell
# Explicitly select a local file inside the repository.
python benchmark/run_benchmark.py --data data/movielens/100K/u.data

# Show supported arguments.
python benchmark/run_benchmark.py --help
```

The terminal prints the output directory, progress, result records, and a final `COMPLETE` message. Each native Experiment's printed table is captured in its `stdout.log` and saved separately as `table.txt`. MF training in the repository uses a Python SGD loop and can take several minutes depending on the machine and system load.

Only `--data` is configurable through the CLI. Hyperparameters are fixed in `run_benchmark.py`; there are no `--epochs`, `--seed`, or `--smoke` options. To change a configuration, keep the `config` dictionary, `model_config` metadata, and actual model constructors consistent.

## Current configuration

| Setting | Value |
| --- | --- |
| Models | Popularity/MostPop, UserKNN, MF in each framework |
| Split | 80% train, 20% test; no validation set |
| Split/model seed | 123 |
| Positive feedback | Rating >= 4.0 |
| Metrics | AUC, NDCG@10, Recall@10 |
| UserKNN | 20 neighbors, cosine |
| Cornac UserKNN | `mean_centered=False`, `weighting=None`, `amplify=1.0` |
| MF | 10 factors, **100 epochs**, learning rate 0.01, regularization 0.02, bias enabled |
| Cornac MF | CPU backend, SGD optimizer, early stopping disabled |
| Threads | BLAS/OpenMP environment variables set to 1; Cornac `num_threads=1` |
| Order | Repository first, then Cornac |
| Repetitions | One run per model, no separate warm-up |

The runner shuffles interactions once with `numpy.random.RandomState(123)`, uses the first `ceil(0.2 * N)` rows for testing, and uses the remainder for training. It rejects duplicate user-item pairs and filters test users/items absent from training. Both frameworks receive these same rows through `BaseMethod.from_splits()`. Their ID mappings and interaction arrays are checked before training.

Evaluation uses all eligible candidates without negative sampling. Positive training items are excluded from candidates; low-rated training items can remain negative candidates. Users without positive test items are skipped. These rules differ from removing every previously seen item when generating recommendations.

`results.json` retains full numeric precision and evaluated-user counts. The tables round values for display. `Train (s)` measures fitting; `Test (s)` includes ranking and metric computation across eligible users, rather than latency for one API request.
