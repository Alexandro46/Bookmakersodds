# Bookmakersodds — Football betting market analysis

**HEC Lausanne · Advanced Data Analytics · Autumn 2026**

This individual research project studies bookmaker probability calibration, favourite–longshot bias, cross-league differences and whether pre-match team-form features improve football outcome forecasts.

## Repository structure

```text
Bookmakersodds/
├── README.md
├── paper.pdf                       # required research paper (add final PDF)
├── requirements.txt
├── recording.mp4                   # required ~15-minute presentation (or link)
├── code/
│   ├── 01_get_data.py              # stage 1: download raw data
│   ├── 02_clean.ipynb              # stage 2: clean and prepare data
│   ├── 03_model.ipynb              # stage 3: estimate/evaluate models
│   ├── 03_model.py                 # stage 3 command-line entry point
│   ├── 04_figures.ipynb            # stage 4: produce figures
│   ├── 04_figures.py               # stage 4 command-line entry point
│   ├── data_processing.py          # shared data loading and probability methods
│   ├── metrics.py                  # calibration metrics and bootstrap inference
│   ├── model_features.py           # pre-match features and predictive models
│   ├── figures.py                  # plotting functions
│   ├── reporting.py                # generated research report
│   └── helpers.py                  # shared project path helpers
├── data/
│   └── football_data/raw/          # downloaded at runtime; not committed
├── figures/                        # generated figures
├── outputs/                        # generated tables and reports; not committed
├── analyze_data.py                 # backwards-compatible entry point
├── download_data.py                # backwards-compatible entry point
└── robust_analysis.py              # supplementary robustness analysis
```

Each notebook covers one stage and is intended to run top-to-bottom in a fresh kernel. Shared calculations are implemented in Python modules and imported by the stage entry points.

## Reproduce the analysis

Use CPython 3.12. The direct dependency versions in `requirements.txt` are pinned to the versions tested by the GitHub Actions smoke workflow. Run command-line commands from the repository root.

### 1. Install the environment

```bash
git clone https://github.com/Alexandro46/Bookmakersodds.git
cd Bookmakersodds
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In Nuvolos, use the provided Python 3.12 Jupyter kernel and install `requirements.txt` in the associated environment if the packages are not already available.

### 2. Obtain the raw data

```bash
python code/01_get_data.py
```

The downloader obtains six seasons (2019/20–2024/25) for the first and second divisions in England, Germany, Italy, Spain and France. It saves the source CSVs under `data/football_data/raw/<season>/` and creates a `manifest.json` containing source URLs and download statuses. Existing files are skipped unless `--overwrite` is used.

The additive margin-removal method floors rare negative longshot probabilities at `1e-12` and renormalises each row so that the resulting values remain valid probabilities.

### 3. Clean and prepare data

Open `code/02_clean.ipynb` and run all cells from a freshly started kernel. It applies the data-loading filters, constructs the analysis sample and calculates proportional, additive, power and Shin implied probabilities. It saves:

- `outputs/cleaned_matches.csv`
- `outputs/data_quality_by_season.csv`

### 4. Estimate models and evaluate calibration

Open `code/03_model.ipynb` and run all cells. The notebook runs `code/03_model.py`, which imports the shared modules and writes the calibration tables, bootstrap results, margin-method comparison, time-ordered model comparison and `outputs/analysis_report.md`.

The model runner reuses `outputs/cleaned_matches.csv` from stage 3. Use `python code/03_model.py --rebuild-data` to rebuild it from the raw CSV files.

### 5. Produce figures

Open `code/04_figures.ipynb` and run all cells. It calls `code/04_figures.py`, which reads the saved calibration-bin table, generates `figures/calibration_curves.png` and displays it in the notebook.

### Optional: robustness extension

The additional analysis can be run from the repository root with:

```bash
python robust_analysis.py --input-dir data/football_data/raw --output-dir outputs --reps 200
```

Use a larger `--reps` value for the final reported robustness analysis. Its outputs are supplementary to the primary four-stage pipeline.

## Data source, attribution and permitted use

The data are obtained from [Football-Data.co.uk](https://www.football-data.co.uk/downloadm.php). The raw CSVs are not redistributed in this repository; the downloader and instructions are provided so the reader can obtain the source files.

Football-Data's [Fair Data Usage policy](https://football-data.co.uk/contact.php) states that its free files are intended for private individuals' personal betting and/or academic research only, and permits manual download or light automated download no more than twice per week. It excludes commercial and AI data-training uses. This repository uses the data for academic research; do not use the downloader for frequent polling, commercial purposes or model-training datasets unrelated to this research. The site also notes that the data are supplied for league-match prediction and that accuracy is not guaranteed. See the source's data page and notes for variable definitions and acknowledgements.

## Runtime and computing resources

Approximate runtime on a standard Nuvolos CPU session: **about 5–20 minutes** for one complete run, excluding time spent resolving source availability or installing packages. The downloader's runtime depends on network access and the source server. The bootstrap calculations and model comparisons are CPU-based. **No GPU, paid API, external database or other paid computing resource is required.** These are planning estimates; record the actual runtime observed on the final Nuvolos run.

## Generated outputs

- `outputs/cleaned_matches.csv`: prepared match-level data.
- `outputs/data_quality_by_season.csv`: source coverage and exclusions.
- `outputs/calibration_by_league.csv` and `calibration_by_league_season.csv`: calibration/probability metrics.
- `outputs/reliability_bins_by_league.csv`: calibration-bin data.
- `outputs/favorite_longshot_bias.csv` and `calibration_slope_regression.csv`: favourite/longshot gaps and calibration slopes.
- `outputs/margin_method_comparison.csv`: sensitivity to margin-removal method.
- `outputs/time_ordered_model_comparison.csv`: out-of-sample metrics by test season and model.
- `outputs/analysis_report.md`: generated narrative summary.
- `figures/calibration_curves.png`: calibration figure.

All tables and figures used in the paper must be regenerated from these scripts/notebooks. Do not rely on an output that cannot be reproduced from the committed code and documented data source.

## Paper and presentation

Add the final SIAM-style research paper as `paper.pdf`. Add the approximately 15-minute project recording as `recording.mp4`, or replace the filename with a stable accessible recording link if the file is too large for GitHub. Include the required appendix listing every generative AI tool and code assistant used and what each was used for.

## Attribution and authorship

Published Python packages are dependencies, not copied project code. Identify the origin of any other reused code in comments where it appears and in the paper appendix. Code drafted or refactored with generative AI assistance must be declared in that appendix, including the tool and the task it assisted with. The student remains responsible for understanding, checking and defending all submitted code and results.

## Reproducibility status

The repository has a GitHub Actions smoke workflow that checks Python imports, script compilation and notebook-cell syntax. These checks do **not** substitute for running all stages end-to-end on Nuvolos with the full source data. The final submission should be made only after the clean-kernel run is complete and the paper's tables and figures have been compared with the regenerated outputs.
