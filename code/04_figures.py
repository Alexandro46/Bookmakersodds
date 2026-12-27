#!/usr/bin/env python3
# Provenance: drafted with ChatGPT (OpenAI) assistance. Task: create a separate command-line stage that makes the calibration figure from the saved model-stage table.
"""Generate repository figures from the saved analysis tables."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from figures import save_reliability_plot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    bins_path = args.output_dir / "reliability_bins_by_league.csv"
    if not bins_path.is_file():
        raise FileNotFoundError(f"{bins_path} not found. Run code/03_model.ipynb first.")
    bins = pd.read_csv(bins_path)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    target = args.figure_dir / "calibration_curves.png"
    save_reliability_plot(bins, target)
    print(f"Figure saved to: {target}")


if __name__ == "__main__":
    main()
