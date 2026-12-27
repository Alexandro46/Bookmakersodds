#!/usr/bin/env python3
# Provenance: drafted with ChatGPT (OpenAI) assistance. Task: create a small orchestration entry point that calls the project's reusable analysis modules; the statistical routines reside in those modules.
"""Run the modelling and statistical-analysis stage of Bookmakersodds."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data_processing import load_matches
from metrics import (
    grouped_metrics,
    calibration_bins,
    bootstrap_bias,
    calibration_slope_regression,
    margin_method_comparison,
)
from model_features import run_model_comparison
from reporting import write_analysis_report
from paper_tables import generate_paper_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/football_data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--rebuild-data", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = args.output_dir / "cleaned_matches.csv"
    audit_path = args.output_dir / "data_quality_by_season.csv"

    if not args.rebuild_data and cleaned_path.exists() and audit_path.exists():
        print(f"Loading prepared data from {cleaned_path}")
        data = pd.read_csv(
            cleaned_path,
            parse_dates=["date"],
            dtype={"season_code": "string", "code": "string"},
        )
        audit = pd.read_csv(audit_path, dtype={"code": "string"})
    else:
        print(f"Preparing data from raw files in {args.input_dir}")
        data, audit = load_matches(args.input_dir)
        data.to_csv(cleaned_path, index=False)

    audit.to_csv(audit_path, index=False)

    seasonal_metrics = grouped_metrics(data, ["tier", "country", "league", "season"])
    seasonal_metrics.to_csv(args.output_dir / "calibration_by_league_season.csv", index=False)

    overall = grouped_metrics(data, ["tier", "country", "league"])
    overall.to_csv(args.output_dir / "calibration_by_league.csv", index=False)

    bins = calibration_bins(data, ["tier", "country", "league"])
    bins.to_csv(args.output_dir / "reliability_bins_by_league.csv", index=False)

    bias = bootstrap_bias(data)
    bias.to_csv(args.output_dir / "favorite_longshot_bias.csv", index=False)

    slopes = calibration_slope_regression(data)
    slopes.to_csv(args.output_dir / "calibration_slope_regression.csv", index=False)

    margins = margin_method_comparison(data)
    margins.to_csv(args.output_dir / "margin_method_comparison.csv", index=False)

    models = run_model_comparison(data)
    models.to_csv(args.output_dir / "time_ordered_model_comparison.csv", index=False)

    write_analysis_report(
        data, overall, bias, slopes, margins, models,
        args.output_dir / "analysis_report.md",
    )

    # Export manuscript tables from the same CSV outputs used by the paper.
    generate_paper_tables(args.output_dir, ROOT / "paper" / "generated")

    print(f"Matches retained: {len(data):,}")
    print(f"Outputs written to: {args.output_dir.resolve()}")
    print("\nTime-ordered model comparison:")
    print(models.groupby("model")[["log_loss", "brier_sum"]].mean().sort_values("log_loss").to_string())


if __name__ == "__main__":
    main()
