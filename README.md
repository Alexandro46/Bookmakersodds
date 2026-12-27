# Bookmakersodds

**HEC Lausanne — Advanced Data Analytics — Autumn 2026**

This project evaluates the calibration of average closing football odds in five European countries. It studies favourite–longshot patterns and tests whether historical team-form variables improve forecasts beyond the bookmaker market.

## 1. Environment

The project is pinned to **CPython 3.12**. Use Python 3.12 for the project environment; other Python versions have not been verified.

From a new terminal:

```bash
git clone https://github.com/Alexandro46/Bookmakersodds.git
cd Bookmakersodds
python --version
python -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

Install the pinned analysis dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Python analysis dependencies are listed in `requirements.txt`. The notebooks must be run in a Jupyter environment. Nuvolos provides the notebook interface for the course. For a local installation, install JupyterLab separately and start it from the repository root:

```bash
python -m pip install jupyterlab
python -m jupyter lab
```

Select a Python 3.12 kernel. Do not run notebook cells out of order.

## 2. Obtain the data

Run this command once from the repository root:

```bash
python code/01_get_data.py
```

The downloader requests **60 CSV files**: six seasons (2019/20–2024/25), five countries (England, France, Germany, Italy, and Spain), and the first two divisions in each country. The files are saved in:

```text
data/football_data/raw/<season_code>/<division_code>.csv
```

The season codes are `1920`, `2021`, `2122`, `2223`, `2324`, and `2425`. The script also writes `data/football_data/raw/manifest.json`, which records each source URL and download status.

A successful download ends with:

```text
All requested league/season files are available.
```

If the script exits with an error, inspect the `status` entries in `manifest.json` and rerun the downloader to retry files that are still missing. Existing files are skipped by default, based on file existence only; the downloader does not validate the contents of skipped files. If a local CSV is incomplete or corrupted, remove that specific file before rerunning, or use `--overwrite` to replace all existing files. Use `--overwrite` only when a refresh is genuinely needed:

```bash
python code/01_get_data.py --overwrite
```

The raw source files are intentionally not committed to Git. They are retained locally under `data/football_data/raw/` and are never edited by the analysis.

**Source-use notice.** The data are from [Football-Data.co.uk](https://www.football-data.co.uk/downloadm.php). The publisher states that use is intended for private individuals' personal betting and/or academic research, and that automated downloading should remain light (no more than twice per week). It excludes commercial and AI-training uses. Read the current [Football-Data.co.uk fair data usage policy](https://www.football-data.co.uk/contact.php) before downloading. This repository downloads the historical inputs for academic research; do not repeatedly run the downloader or redistribute the raw CSV files. See [data/README.md](data/README.md) for the data-folder note.

## 3. Run the analysis in order

Run each notebook from a **fresh kernel**, using **Restart Kernel and Run All**. Start the next stage only after the previous notebook has completed without errors. The notebooks locate the project root by searching for `code/helpers.py`, so open them from this cloned repository.

### Stage 1 — Download

Already covered in Section 2:

```bash
python code/01_get_data.py
```

### Stage 2 — Clean and prepare

Open and run every cell in:

```text
code/02_clean.ipynb
```

This stage reads the 60 raw CSV files, validates the match result, dates, team names and average closing odds, calculates the proportional, additive, power and Shin probabilities, and writes:

- `outputs/cleaned_matches.csv` — prepared match-level dataset.
- `outputs/data_quality_by_season.csv` — input coverage and data-quality counts.

The notebook prints the number of retained matches and displays the audit table.

### Stage 3 — Estimate models and run robustness checks

Open and run every cell in:

```text
code/03_model.ipynb
```

The notebook runs two scripts in sequence:

1. `code/03_model.py` — the main calibration and predictive analysis. It loads the prepared data from Stage 2 and writes:
   - `outputs/calibration_by_league_season.csv`
   - `outputs/calibration_by_league.csv`
   - `outputs/reliability_bins_by_league.csv`
   - `outputs/favorite_longshot_bias.csv`
   - `outputs/calibration_slope_regression.csv`
   - `outputs/margin_method_comparison.csv`
   - `outputs/time_ordered_model_comparison.csv`
   - `outputs/analysis_report.md`
   - four LaTeX tables in `paper/generated/`, generated from the same CSV outputs used by the paper.
2. `code/robustness.py` — supplementary tier comparisons, block-bootstrap checks, primary-versus-exploratory tests, paired model-versus-market comparisons, and a sequential data-pipeline audit. The notebook runs this with **1,000 bootstrap replications** and random seed `2026`. It writes:
   - `outputs/pipeline_audit.csv`
   - `outputs/bias_by_margin_method_and_bootstrap.csv`
   - `outputs/tier_difference.csv`
   - `outputs/primary_vs_exploratory_tests.csv`
   - `outputs/paired_model_tests.csv`

The model stage uses the saved cleaned dataset from Stage 2. The supplementary robustness script rereads the raw source files because it also audits exclusions and constructs some team-form histories from all played matches, including matches without usable closing odds.

### Stage 4 — Generate figures

Open and run every cell in:

```text
code/04_figures.ipynb
```

This stage reads `outputs/reliability_bins_by_league.csv`, generates `figures/calibration_curves.png`, and displays the image in the notebook. This figure is used in the paper and must remain committed to Git.

## 4. Expected reproduction checks

After a complete run, check that these files exist:

```text
data/football_data/raw/manifest.json
outputs/cleaned_matches.csv
outputs/data_quality_by_season.csv
outputs/calibration_by_league.csv
outputs/calibration_by_league_season.csv
outputs/reliability_bins_by_league.csv
outputs/favorite_longshot_bias.csv
outputs/calibration_slope_regression.csv
outputs/margin_method_comparison.csv
outputs/time_ordered_model_comparison.csv
outputs/analysis_report.md
outputs/pipeline_audit.csv
outputs/bias_by_margin_method_and_bootstrap.csv
outputs/tier_difference.csv
outputs/primary_vs_exploratory_tests.csv
outputs/paired_model_tests.csv
paper/generated/table1_sample.tex
paper/generated/table2_margin_methods.tex
paper/generated/table3_favourite_longshot.tex
paper/generated/table4_models.tex
figures/calibration_curves.png
```

With the source files used for this project, the expected cleaned sample is **23,009 matches**: **10,707 first-division** and **12,302 second-division** matches. The data-quality audit should cover 60 league-season files. These counts are useful checks against accidentally incomplete downloads; if they differ, inspect the manifest and audit before interpreting the results.

The four `paper/generated/*.tex` files are derived outputs and are intentionally excluded from Git. They are recreated automatically by `code/03_model.py` and are required when compiling `paper/main.tex`. The `outputs/` folder and raw downloads are also excluded from Git. The calibration figure is the exception: it is part of the paper and should be committed.

## 5. Runtime and computing resources

The workflow uses CPU-based NumPy, pandas, SciPy, scikit-learn and Matplotlib. It does not require a GPU, paid API, or external computing service. The main computational cost is Stage 3, which includes bootstrap inference and time-ordered model fitting.

**Planning estimate:** allow approximately **5–20 minutes for the analysis stages after the CSV files have been downloaded**. This is an estimate, not a measured result from a clean Nuvolos run; download time depends on network conditions. For the final reproduction check, record the elapsed time in Nuvolos and replace this estimate with the observed runtime.

## 6. Automated checks and their scope

The GitHub Actions workflow `.github/workflows/ci.yml` runs on pushes and pull requests. It:

- compiles the Python files;
- imports the analysis modules and checks numerical probability invariants for the four margin-removal methods;
- exercises the plotting function;
- tests generation of the four LaTeX manuscript tables using small synthetic input files; and
- validates notebook JSON and Python syntax in code cells.

These are **smoke tests**, not a full end-to-end reproduction. They do not download all 60 source files, execute the notebooks against the full dataset, run the complete bootstrap analysis, or compile the paper. A successful Actions run therefore confirms that the tested modules and helper functions pass those checks; it does not replace the four-stage reproduction test above.

For the course submission, the recommended final test is to clone the public repository into a new, empty folder (or use a clean Nuvolos workspace), follow Sections 1–4 without relying on files from the original working directory, and confirm that all listed outputs are recreated. Run each notebook from a fresh kernel.

## 7. Repository structure and submission files

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── README.md
├── code/
│   ├── 01_get_data.py
│   ├── 02_clean.ipynb
│   ├── 03_model.ipynb
│   ├── 03_model.py
│   ├── 04_figures.ipynb
│   └── reusable modules (*.py)
├── figures/
│   └── calibration_curves.png
└── paper/
    ├── main.tex
    └── project_references.bib
```

The course repository must also contain the final SIAM-style research paper as `paper.pdf` and the approximately 15-minute presentation as `recording.mp4` or a stable accessible link recorded in this README. These are submission artefacts; they are not generated by the Python analysis pipeline.

The paper's appendix declares the use of ChatGPT and the tasks for which it provided assistance. The research idea, core analysis and robustness work are the author's. The author remains responsible for understanding and verifying all submitted code, outputs and conclusions.
