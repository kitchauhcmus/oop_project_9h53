# Technical Report

The English report contains Part I: Design Document and Part II: Experimental Report. Edit `main.tex` and compile it to generate `report.pdf`. The compiled PDF is excluded from Git.

## Files

| Path | Purpose |
| --- | --- |
| `main.tex` | Entry point, cover information, and chapter spacing. |
| `reportDoCS2025.cls`, `logos/` | Original template and logo assets, preserved unchanged. |
| `acknowledgements.tex`, `summary.tex`, `symbol_lists.tex` | Front matter. |
| `sample_chapter.tex` | Loads the two report parts, chapters, appendix, and result definitions. |
| `chapters/` | Architecture, class design, OOP, experiments, results, limitations, and reproduction instructions. |
| `figures/diagrams/` | Six original vector PDF diagrams embedded in Chapters 1 and 2. |
| `biblio.bib` | Bibliography entries. |
| `evidence/` | Benchmark driver, measured results, logs, and verification manifest. `results.tex` is required to compile the report. |

The template uses Latin Modern fonts and its original colours and margins. English labels, T1 encoding, chapter spacing, and lists of tables and figures are configured in `main.tex`.

## Compile

Run from this folder with pdfLaTeX and Biber:

```text
pdflatex -shell-escape -jobname=report main.tex
biber report
pdflatex -shell-escape -jobname=report main.tex
pdflatex -shell-escape -jobname=report main.tex
```

On Overleaf, upload the source folders and select `main.tex` and pdfLaTeX. The original class loads `minted`, so the TeX environment must support its requirements. Local build files and the compiled report are excluded by `.gitignore`; evidence logs and the PDF diagrams and logos remain in Git. `.gitattributes` preserves the original binary assets and template bytes.

## Experimental evidence

`evidence/benchmark.json` contains measured results for three project models and three Cornac models: an 80/20 split, seed 123, 100 MF epochs, positive threshold 4, and Top-10 evaluation. `benchmark.py` reproduces the comparison; `benchmark.log` records its output. `tests.log` records 227 tests and 50 subtests passed, with one TestClient/httpx deprecation warning. `manifest.json` records input hashes, preserved assets, and PDF checks.

See the appendix for reproduction commands and the limitations chapter for the single-seed and UserKNN-comparison qualifications.

## Cover information

Replace the blank rule in `\supervisors{...}` in `main.tex` with the confirmed supervisor name before submission.
