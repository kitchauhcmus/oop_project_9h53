# Technical Report

LaTeX source for the Design Document and Experimental Report.

## Build and preview

Requires pdfLaTeX and Biber (MiKTeX or TeX Live), plus LaTeX Workshop in VS Code.

1. Open this `report` folder in VS Code.
2. Open `main.tex` and press **Ctrl+Alt+B** to compile.
3. Press **Ctrl+Alt+V** to view the PDF.

The PDF is saved at **`build/report.pdf`**. Copy this file to submit or share it.
After cloning, compile once before viewing. Generated files in `build/` are excluded from Git.

## Source files

- `main.tex`: cover and document entry point.
- `chapters/`, `figures/`: report text and diagrams.
- `reportDoCS2025.cls`, `logos/`: original template assets.
- `evidence/`: benchmark results, logs, and reproduction script.

For running the application and tests, see the [project README](../README.md).
