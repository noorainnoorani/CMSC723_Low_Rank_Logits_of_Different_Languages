# Report

- [REPORT.md](REPORT.md): results, interpretation, and limitations.
- [APPENDIX.md](APPENDIX.md): sampling, implementation, and numerical methods.
- [paper/main.tex](paper/main.tex): submission-style report (Results 1–3 and the 300-seed supplement). Build with `latexmk -pdf main.tex` in `paper/`.
- [presentation.md](presentation.md) and [presentation.pdf](presentation.pdf): Marp source and exported slides.
- `figures/main/` and `figures/supp/`: figures for the main report and supplementary checks.
- `figures/presentation/`: slide diagrams, including an editable draw.io SVG.

See the [root README](../README.md) for the project overview and reproduction instructions.

## Presentation PDF

Preview `presentation.md` with the Marp VS Code extension. The `Build slides PDF` GitHub Actions workflow generates `report/presentation.pdf` when the deck or referenced figures change. On the default branch it commits the PDF when changed; pull requests and other branches can download it from the workflow run's `presentation-pdf` artifact. Automatic pushes require Actions write permission and compatible branch protection. The workflow can also be run manually.

The diagrams `figures/presentation/matrix-workflow.drawio.svg`, `figures/presentation/model-architecture.drawio.svg`, and `figures/presentation/sampling-protocols.drawio.svg` contain draw.io editing data and can be opened in diagrams.net or a compatible VS Code extension.
