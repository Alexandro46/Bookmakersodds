# Paper source and compilation

The SIAM manuscript source is `main.tex`, and its references are in `project_references.bib`.

Before compiling, run the repository workflow through `code/03_model.ipynb`. This creates the four LaTeX table files under `paper/generated/` from the saved analysis CSV files. Run `code/04_figures.ipynb` to create the reliability diagram under `figures/`.

For an Overleaf build, upload:
- `main.tex` and `project_references.bib`;
- all four generated `paper/generated/*.tex` table files, preserving the `generated/` folder;
- `figures/calibration_curves.png`, preserving the `figures/` folder;
- the SIAM class and bibliography style files supplied with the official course template.

Set `main.tex` as the main document and compile with BibTeX. The final PDF should be saved in the repository root as `paper.pdf`, as required by the course instructions.

The generated LaTeX tables are excluded from Git because they are reproducible outputs. The generator is `code/05_paper_tables.py`; do not edit the generated table values manually.
