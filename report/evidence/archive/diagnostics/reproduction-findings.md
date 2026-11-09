# Experiment reproduction and diagnosis — 5 November 2026

## Reproduction

Run from the repository root, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -u -m report.evidence.benchmark --data data/movielens/100K/u.data --output output/reproduction/benchmark.json
.\.venv\Scripts\python.exe -u -m report.evidence.archive.diagnostics.diagnose --output-dir output/reproduction
```

Cornac is a benchmark dependency, separate from the project runtime dependencies.
This run used Python 3.14.5, NumPy 2.5.4, SciPy 1.18.1, and Cornac 3.0.1 on
Windows 11, Intel Family 6 Model 186. The original report used Python 3.12.14.
Both scripts set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1
before importing numerical libraries; Cornac models explicitly use one thread.

The benchmark verifies dataset mappings, all interaction arrays, and timestamps
between frameworks before fitting. Input SHA256, split hashes and all **18
reported metric values matched the original evidence exactly**, despite the
Python-version difference. The split has 80,000 training interactions, 19,971
retained test interactions, 1,656 training items, and 918 eligible test users.

| System | Model | AUC | NDCG@10 | Recall@10 | Train seconds |
|---|---|---:|---:|---:|---:|
| Project | Popularity | 0.868115 | 0.144417 | 0.120718 | 0.001569 |
| Project | UserKNN | 0.848170 | 0.226367 | 0.186774 | 0.059453 |
| Project | MF | 0.712841 | 0.034433 | 0.025469 | 152.523278 |
| Cornac | MostPop | 0.868115 | 0.144417 | 0.120718 | 0.004479 |
| Cornac | UserKNN | 0.695988 | 0.000509 | 0.000876 | 0.155745 |
| Cornac | MF | 0.718268 | 0.037462 | 0.026934 | 0.387880 |

These are single-run wall times. The original project MF times were 183.98 s
in the report benchmark and 230.88 s in the older application export. Runtime
need not match across machines and runs; the ranking metrics did match.

## UserKNN: low Top-K quality is reproduced, and evaluators agree

The diagnostic caches each fitted model's scores and supplies exactly the same
candidate-aligned scores and full-sort ranking to both evaluators. Aggregate
and every per-user metric agree within absolute tolerance 1e-12 for every
variant. Cached original scores also reproduce both original KNN metric rows.
Cornac's scalar and vector scoring paths agree exactly on 420 fixed sampled
user/item pairs. This rules out those evaluator and vector/scalar discrepancies
as explanations for this run; it does not prove every possible input is correct.

The observed failure is extreme preference for rare items. Original Cornac
UserKNN retrieves just **5 positive occurrences across 918 Top-10 lists**,
versus **1,563** for the project. Of Cornac's 9,180 recommendations, **99.13%**
have at most five training ratings; median training support is **2**. The
project median is **227**, with no recommendations of support at most five.
Cornac uses only 45 distinct recommended items across these lists, versus 400
for the project. The JSON includes examples with raw user/item IDs.

The algorithms differ in several linked choices:

* Project cosine uses the complete zero-filled vectors. Cornac computes its
  denominator on co-rated items. Two users sharing only one positive-valued
  rating therefore have cosine 1 in Cornac. There are 93,476 ordered off-diagonal
  pairs with similarity within 1e-12 of 1; 77,594 share just one item.
* Project selects one global set of ten neighbours for each user. Cornac selects
  up to ten raters separately for each item, and retains self-similarity.
* Project divides every item's weighted sum by the same sum of its ten neighbour
  weights. An unrated entry contributes zero. Cornac divides by the weights of
  the selected raters for that particular item. A movie with one qualifying
  rater can receive a high score without a support penalty: a lone raw rating
  of 5 gives approximately `(weight * 5) / weight = 5`.
* With explicit ratings, Cornac predicts from neighbour rating deviations and
  adds the target user's mean, even when `mean_centered=False`. That option
  controls the matrix used for similarity. Project uses raw ratings.

Controlled ablations used the same train/test split and no test-driven tuning:

| Scoring variant | AUC | NDCG@10 | Recall@10 |
|---|---:|---:|---:|
| Original project | 0.848170 | 0.226367 | 0.186774 |
| Project: change only to per-item denominator | 0.819178 | 0.036943 | 0.047766 |
| Project: change only to centered scoring | 0.633690 | 0.223101 | 0.178234 |
| Original Cornac | 0.695988 | 0.000509 | 0.000876 |
| Cornac: full-vector cosine only | 0.747511 | 0.005299 | 0.006641 |
| Cornac: raw-rating scoring only | 0.755511 | 0.002217 | 0.000871 |
| Cornac: full-vector cosine and raw scoring | 0.761229 | 0.001829 | 0.000567 |

Cornac variants keep its per-item neighbour selection, normalization and
self-similarity policy. Full-vector cosine uses the project's float32-derived
similarities cast to float64, with diagonal set to 1 to retain Cornac's policy.
The project denominator ablation holds its similarities and global neighbours
fixed. Its large Top-K drop directly demonstrates sensitivity to normalization.
Centering alone leaves project NDCG almost unchanged, while removing centering
from Cornac does not restore Top-K quality. Explaining the original result only
by rating centering is therefore insufficient. These controls support a joint
effect of neighbour selection, normalization and unreliable high similarities;
they do not uniquely attribute the entire gap to one choice.

The project scoring rule also favours popular items with support among several
neighbours. Higher scores here do not establish universal algorithm superiority.
Tune alternatives using a validation split, then evaluate once on a fresh
holdout rather than choosing a configuration using this test table.

## MF: interpreted SGD is the runtime bottleneck

The project executes **80,000 interactions x 100 epochs = 8,000,000 Python-level
updates**, each with indexing, scalar operations, a tiny dot product and
temporary NumPy vectors. Cornac's CPU backend performs factor-level updates
in compiled Cython with typed buffers. Both used one thread and 100 epochs;
Cornac's early stopping defaults to False. The measured training gap is
**393.2x**. It is not evidence of GPU use or different epoch counts.

One-epoch cProfile output is saved as `output/reproduction/mf-profile.txt` and
binary stats as `mf-one-epoch.prof`. It places almost all time in
`MatrixFactorization._fit_internal`, with 80,000 dot calls and negligible
data-extraction time. NumPy operations within that Python function are charged
to the function, so this profile does not separate each allocation/ufunc cost.
The source and profile support moving the inner loop to compiled code rather
than optimizing data loading or evaluation to address this training gap.

There is a separate numerical issue in the project SGD implementation:

```python
pu = P[u]                 # view of P[u]
P[u] = pu + ...           # also changes pu
Q[i] = qi + lr * (err * pu - reg * qi)  # uses UPDATED pu
```

Cornac saves each old user/item factor before updating either. A one-interaction
control confirms the project uses updated P; the maximum Q difference from
simultaneous old-factor SGD is approximately 0.000236887. This explains a
specific semantic difference, not the measured runtime gap or the full metric
gap. Initialization also differs (project std 0.1 versus Cornac std 0.01), as
do RNG choice and epoch ordering (project shuffles; Cornac's CPU loop traverses
the supplied order). Equal seeds and hyperparameters do not make these identical
training procedures.

Before optimizing production MF, decide whether to retain the current update
rule or adopt simultaneous old-factor SGD, then test a compiled implementation
against a small reference with identical initialization and interaction order.
Changing that rule requires a new benchmark; these results retain the original.

## Changes and artifacts

No project algorithms, installed dependencies, old measurement files or report
result tables were changed. `benchmark.py` now records the actual date and
timestamp, processor and explicit thread environment instead of a hardcoded
date. `diagnose.py` provides the controlled checks described above.

Outputs live in `output/reproduction/`: `benchmark.json`, `diagnostics.json`,
`mf-profile.txt`, and `mf-one-epoch.prof`. The output folder was already untracked
before this work. The scripts and this note can be retained independently of
those machine-specific outputs.

Source locations: `recsys/models/user_knn.py`,
`recsys/models/matrix_factorization.py`, and the installed Cornac 3.0.1 files
`models/knn/recom_knn.py`, `models/knn/similarity.pyx`, `models/knn/similarity.h`,
and `models/mf/backend_cpu.pyx` under `.venv/Lib/site-packages/cornac/`.
