# Bookmakersodds

**HEC Lausanne — Advanced Data Analytics — Autumn 2026**

This project evaluates the calibration of average closing football odds in five European countries. It studies favourite–longshot patterns and tests whether historical team-form variables improve forecasts beyond the bookmaker market.

## Reproduce the project

Use Python 3.12. From a fresh clone:

```bash
git clone https://github.com/Alexandro46/Bookmakersodds.git
cd Bookmakersodds
python -m venv .venv
# Activate .venv, then:
python -m pip install -r requirements.txt
```

Run the stages in order:

1. `python code/01_get_data.py` — download the 60 Football-Data.co.uk CSV files for seasons 2019/20–2024/25 and both divisions in England, France, Germany, Italy and Spain.
2. Run all cells in `code/02_clean.ipynb` — validate and clean the matches, calculate the four margin-adjusted probability sets, and save the prepared dataset and data-quality audit.
3. Run all cells in `code/03_model.ipynb` — calculate the calibration and predictive results, run the supplementary tier and paired-model bootstrap checks, and generate the LaTeX table files in `paper/generated/` from the saved CSV results.
4. Run all cells in `code/04_figures.ipynb` — generate `figures/calibration_curves.png`. Keep this figure in Git because it appears in the paper.

Each notebook is a separate stage and is designed to run top-to-bottom in a fresh kernel. Shared calculations are kept in the Python modules under `code/`. The supplementary bootstrap analysis is implemented in `code/robustness.py` and is called by the model-stage notebook. The paper tables are exported from the pipeline's CSV outputs by the shared helper `code/paper_tables.py`, which is called automatically by `code/03_model.py`; the LaTeX source includes those generated files rather than maintaining a second, manually typed set of numbers.

## Data and packages

The data come from [Football-Data.co.uk](https://www.football-data.co.uk/downloadm.php). The raw CSVs are not committed; the downloader and `data/README.md` explain how to obtain them. The source's fair-use terms restrict use to private personal betting and/or academic research and limit automated downloads; please read the [source policy](https://www.football-data.co.uk/contact.php) before downloading. The project keeps the source CSVs unchanged under `data/football_data/raw/`.

Install the pinned dependencies with `python -m pip install -r requirements.txt`. The analysis uses CPU-based NumPy, pandas, SciPy, scikit-learn and Matplotlib; no GPU or paid service is required. The README's current 5–20 minute estimate is provisional. Record the actual elapsed time from the final clean Nuvolos run before submission.

## Repository outputs and submission files

The pipeline writes intermediate datasets and result tables to `outputs/` and generated LaTeX tables to `paper/generated/`; these reproducible intermediate files are excluded from Git. The calibration plot `figures/calibration_curves.png`, which is included in the paper, should be committed.

The repository submission must also contain:
- `paper.pdf` — the SIAM-style research paper.
- `recording.mp4` or a stable accessible link — approximately 15 minutes presenting the project.
- `requirements.txt` — the pinned Python dependencies.

The paper's appendix declares the use of ChatGPT and the tasks for which it provided assistance. The research idea, core analysis and robustness work are the author's. The author remains responsible for understanding and verifying all submitted code, outputs and conclusions.
