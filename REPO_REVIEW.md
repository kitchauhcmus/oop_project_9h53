# Repository Review

Reviewed on November 10, 2026. This records the scope and results of the repository review accompanying the updated root README.

## Changes Made

- Rewrote the root README in English with setup, offline examples, MovieLens training, outputs, serving, extension guides, and the pinned Cornac comparison.
- Updated benchmark setup instructions, folder structure, and links to the selected result.
- Updated the test guide for Netflix, Precision, GlobalAvg, exception compatibility, and failed-refit recovery; removed the obsolete test count.
- Fixed `BaseRecommender.fit()` retaining a successful fitted flag after a later training failure. A failed internal refit now blocks predictions until a successful fit. Added regression tests for Popularity, UserKNN, and MF, including recovery.
- Used a context manager when saving model pickle files so file handles close reliably.
- Replaced the obsolete MF acceleration example's unsupported `backend`/`training_backend` usage with a timing utility for the current Python/NumPy implementation. It supports positive epoch/repeat counts and does not require Numba.
- Corrected cache-location documentation and the Experiment output-directory comment.
- Changed the model example's console labels to English so it runs under Windows terminals using a legacy encoding without `UnicodeEncodeError`.
- Ignored generated output, temporary work, caches, and additional virtual environments. Benchmark evidence remains tracked.

## Verification

- Full suite after changes: **328 passed, 52 subtests passed** using the project's `.venv` environment.
- The pre-change baseline was 325 tests and 52 subtests; the three added cases cover failed-refit recovery across the main models.
- Benchmark evidence is pinned to `20261109T155557_675802Z`; the selected metadata/results hashes are validated by `python benchmark/update_report.py`.
- Parsed all 60 active Python files, including `main.py`; compiled 38 Python documentation blocks across 17 Markdown files; checked 42 local links and anchors. No errors were found. All six README benchmark rows match the selected JSON after rounding.
- Ran the offline evaluation and model examples, the local MovieLens example on 120 synthetic UIRT rows (one MF epoch), and the MF timing utility (one epoch, two repetitions). The timing utility rejects an invalid zero epoch count with a clear CLI error.
- Ran `main.py` with the loader replaced by the same synthetic rows and output paths isolated under ignored `data/review/`. All three models fitted and saved. Executed the root README's Python example successfully. These are workflow smoke checks, not MovieLens quality or performance measurements.
- Verified `benchmark/run_benchmark.py --help` in the Cornac environment and ran `benchmark/update_report.py`; selected hashes passed and no pinned evidence was changed.
- Checked both existing environments using `uv pip check`: all 22 installed benchmark-environment packages and all 90 project-environment packages are compatible. The benchmark interpreter reports Python 3.12.12, NumPy 2.5.4, SciPy 1.18.1, and Cornac 2.6.0.

## Scope and Remaining Limitations

- Preserved the working tree's existing removal of report/slide LaTeX sources. The current `submission/` directory contains the compiled report and slides; no PDFs were rewritten during this review.
- At review time, the old report/slide files remain tracked deletions and `submission/` is untracked. Nothing was staged or committed; review this existing layout change when preparing the next commit.
- Reviewed the active library, examples, benchmark utilities, dependency declarations, tests, and documentation. Historical benchmark source snapshots were left unchanged.
- No full MovieLens training or new Cornac comparison was run. Local synthetic examples and the existing pinned results provide the review checks; timings in the README remain historical measurements.
- Netflix remote downloads remain unverified because the mirror returned HTTP 403 during the earlier check. The Netflix tests cover local CSV and mocked downloads.
- Existing limitations remain documented in the root README: dense UserKNN storage, Python SGD, in-memory parsing, no validation-based early stopping, trusted-pickle loading, no automatic retraining, and no API train/test-overlap check.
- The passing test suite and focused review do not establish production readiness or exhaustive correctness for all external inputs and environments.
