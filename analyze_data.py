#!/usr/bin/env python3
# Provenance: drafted with ChatGPT (OpenAI) assistance. Task: replace a duplicated legacy analysis script with a backwards-compatible wrapper that delegates to the modular pipeline.
"""Backward-compatible entry point for the modular Bookmakersodds pipeline."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

from data_processing import SEASONS, LEAGUES, ODDS, OUTCOMES, season_label, load_matches
from metrics import fit_calibration_slope
from model_features import add_pre_match_form


def main() -> None:
    runpy.run_path(str(CODE_DIR / "03_model.py"), run_name="__main__")


if __name__ == "__main__":
    main()
