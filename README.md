# Bookmakersodds — Football betting market analysis

**HEC Lausanne · Advanced Data Analytics · Autumn 2026**

This repository contains the reproducible workflow for the research project on bookmaker probability calibration, favourite–longshot bias, cross-league differences and whether historical team-form features improve forecasts.

## Project structure

```text
Bookmakersodds/
├── README.md
├── requirements.txt
├── code/
│   ├── 01_get_data.py
│   ├── 02_clean.ipynb
│   ├── 03_model.py
│   ├── 03_model.ipynb
│   ├── 04_figures.ipynb
│   └── helpers.py
├── data/
│   └── football_data/raw/   # downloaded at runtime; not committed
├── figures/                 # generated figures
├── outputs/                 # generated tables and reports; not committed
├── download_data.py         # original root-level entry point, retained
├── analyze_data.py          # original root-level analysis, retained
└── robust_analysis          # original robustness add-on, retained
```

The root-level scripts are retained as compatibility entry points. The numbered workflow under `code/` is the recommended route for a fresh reproduction.

## Reproduce the analysis

Run commands from the repository root unless a step explicitly says to open a notebook.

### 1. Create an environment and install packages

Python 3.11 or 3.12 is recommended for a clean reproduction environment.

```bash
git clone https://github.com/Alexandro46/Bookmakersodds.git
cd Bookmakersodds
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Download the raw match data

```bash
python code/01_get_data.py
```

The downloader retrieves Football-Data.co.uk CSV files for the 2019/20–2024/25 seasons, covering the first and second divisions in England, Germany, Italy, Spain and France. Original source CSVs are saved under `data/football_data/raw/<season>/`. A `manifest.json` records source URLs and each file's download status. Existing files are skipped unless `--overwrite` is supplied.

### 3. Clean and inspect the data

Open `code/02_clean.ipynb` in JupyterLab and run its cell(s).

The notebook calls the repository's existing `load_matches` routine and saves:

- `outputs/cleaned_matches.csv`: the prepared match-level dataset, including implied probabilities and analysis fields.
- `outputs/data_quality_by_season.csv`: source coverage and data-quality counts.

The cleaning notebook reuses the same filters and probability calculations as the original analysis; it does not introduce a new modelling specification.

### 4. Run the models and statistical analysis

Open `code/03_model.ipynb` and run it, or execute the script directly:

```bash
python code/03_model.py
```

The script uses the prepared dataset created in stage 3 when it is available. If it is missing, the script rebuilds it from the raw CSVs. Use `--rebuild-data` to force a fresh reload:

```bash
python code/03_model.py --rebuild-data
```

The original analysis calculations are preserved. The workflow reports log loss and multiclass Brier scores, calibration curves and bins, favourite/longshot gaps, bootstrap confidence intervals, alternative bookmaker-margin removal methods and time-ordered model comparisons.

Generated tables and the analysis report are written to `outputs/`.

### 5. Generate and inspect figures

Open `code/04_figures.ipynb` and run it after stage 4. It copies the generated calibration plot to `figures/calibration_curves.png` and displays it in the notebook.

## Data source and storage

Raw match data comes from [Football-Data.co.uk](https://www.football-data.co.uk/downloadm.php). The raw CSVs are generated inputs and are not committed to Git. Run stage 2 to download them again. The downloader preserves source files unchanged and writes a manifest.

Generated datasets, analysis outputs and figures are not required to clone the code. They are recreated by following the numbered workflow.

## Main outputs

- `outputs/cleaned_matches.csv`: prepared match-level data.
- `outputs/data_quality_by_season.csv`: data coverage and exclusions.
- `outputs/calibration_by_league.csv` and `calibration_by_league_season.csv`: probability metrics.
- `outputs/reliability_bins_by_league.csv` and `figures/calibration_curves.png`: calibration bins and plot.
- `outputs/favorite_longshot_bias.csv` and `calibration_slope_regression.csv`: favourite/longshot gaps and calibration-slope estimates.
- `outputs/margin_method_comparison.csv`: sensitivity to alternative margin-removal methods.
- `outputs/time_ordered_model_comparison.csv`: out-of-sample results by test season and model.
- `outputs/analysis_report.md`: generated narrative summary.

## Paper and recording

The current repository tree does not contain `paper.pdf` or `recording.mp4`. Add those files in the repository (or add stable links here) before treating them as included project deliverables. Large video files are better shared through a stable external link or Git LFS rather than an ordinary Git commit.

## Reproducibility note

The code and workflow structure have been organised while retaining the original top-level scripts and analysis procedures. The end-to-end numerical results still need to be rerun on a clean environment with all source CSVs available; the notebooks are provided as reproducible entry points, not as evidence that a clean-machine run has already passed.
