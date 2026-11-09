# Technical Report

LaTeX source for the Design Document and Experimental Report.

## Build and preview

Requires pdfLaTeX and Biber (MiKTeX or TeX Live), plus LaTeX Workshop in VS Code.

1. Open the project root or this `report` folder in VS Code with LaTeX Workshop enabled.
2. Open `main.tex` (English) or `main-vi.tex` (Vietnamese) and press **Ctrl+Alt+B** to compile.
3. Press **Ctrl+Alt+V** to view the PDF.

The PDFs are saved at **`build/main.pdf`** and **`build/main-vi.pdf`**, respectively.
Copy the desired file to submit or share it. Each language has separate auxiliary files.
After cloning, compile once before viewing. Generated files in `build/` are excluded from Git.

The workspace settings use the MiKTeX executables installed on this Windows computer.
If you move the project to another computer, adjust `latex-workshop.latex.tools`
in the active `.vscode/settings.json` to match that computer's TeX installation.

For the Vietnamese command-line build and `output/pdf/report-vi.pdf`, see
[vi/README.md](vi/README.md).

## Source files

- `main.tex`: cover and document entry point.
- `chapters/`, `figures/`: report text and diagrams.
- `reportDoCS2025.cls`: document class; `logos/symbol-hcmus.png`: university logo used on the Vietnamese cover.
- [evidence/](evidence/README.md): benchmark preparation, run instructions, results, and archived checks.

For running the application and tests, see the [project README](../README.md).
