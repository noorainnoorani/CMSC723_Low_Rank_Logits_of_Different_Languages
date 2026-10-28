# Presentation slides

`presentation.md` is a Marp slide deck. Preview it with the Marp extension for VS Code and export it to PDF or other formats. The deck references figures in `../report/figures/` and `../results/figures/`, so include those files if you move the slides.

`figures/matrix-workflow.drawio.svg` is an SVG with embedded draw.io editing data. Open it in diagrams.net or a compatible VS Code extension to edit it. The displayed SVG and embedded diagram describe the same workflow; after editing and saving, its appearance follows the editor's SVG export.

## Generate a PDF with GitHub Actions

A push or pull request changing the slides, referenced figures, or workflow runs `Build slides PDF` and generates `slides/presentation.pdf`. On pushes to the default branch and manual runs on the default branch, GitHub Actions commits and pushes the PDF if it has changed. Changes to the PDF alone do not trigger another run.

For pull requests and other branches, the workflow does not commit the PDF. Download it from **Actions → Build slides PDF → workflow run → Artifacts → presentation-pdf**. Automatic pushes require Actions write permission and a branch protection configuration that permits the push. Push the workflow, slides, and referenced figures to the repository to enable it.
