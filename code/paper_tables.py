#!/usr/bin/env python3
# Provenance: ChatGPT (OpenAI) assisted with drafting this table-export script.
# Task: convert the project's saved analysis CSV files into LaTeX tables used by paper/main.tex.
"""Generate the manuscript tables from the CSV outputs of the analysis pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
DEFAULT_OUTPUT_DIR = PAPER_DIR / "generated"


def require_columns(data: pd.DataFrame, columns: list[str], filename: str) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}")


def write_table(output_dir: Path, filename: str, rows: list[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / filename).write_text("\n".join(rows) + "\n", encoding="utf-8")


def generate_sample_table(outputs: Path, destination: Path) -> None:
    filename = "cleaned_matches.csv"
    data = pd.read_csv(outputs / filename)
    require_columns(data, ["country", "league", "tier"], filename)

    order = [
        ("England", "Premier League", "top"),
        ("France", "Ligue 1", "top"),
        ("Germany", "Bundesliga", "top"),
        ("Italy", "Serie A", "top"),
        ("Spain", "La Liga", "top"),
        ("England", "Championship", "second"),
        ("France", "Ligue 2", "second"),
        ("Germany", "2. Bundesliga", "second"),
        ("Italy", "Serie B", "second"),
        ("Spain", "Segunda División", "second"),
    ]
    rows = [
        r"\begin{tabular}{llr}",
        r"\toprule",
        r"Country & Competition & Matches \\",
        r"\midrule",
    ]
    for country, league, tier in order:
        count = int(((data["country"] == country) & (data["league"] == league)
                     & (data["tier"] == tier)).sum())
        rows.append(f"{country} & {league} & {count:,} " + r"\\")
    first = int((data["tier"] == "top").sum())
    second = int((data["tier"] == "second").sum())
    rows += [
        r"\midrule",
        f"First divisions & Five competitions & {first:,} " + r"\\",
        f"Second divisions & Five competitions & {second:,} " + r"\\",
        f"All competitions & Ten competitions & {len(data):,} " + r"\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write_table(destination, "table1_sample.tex", rows)


def generate_margin_table(outputs: Path, destination: Path) -> None:
    filename = "margin_method_comparison.csv"
    data = pd.read_csv(outputs / filename)
    require_columns(
        data,
        ["margin_method", "tier", "league", "market_log_loss", "market_brier_sum",
         "calibration_slope", "slope_ci95_low", "slope_ci95_high"],
        filename,
    )
    selected = data[(data["tier"] == "top") & (data["league"] == "All divisions in tier")]
    methods = ["proportional", "additive", "power", "shin"]
    rows = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Log loss & Brier score & Slope & 95\% bootstrap interval \\",
        r"\midrule",
    ]
    for method in methods:
        record = selected[selected["margin_method"] == method]
        if len(record) != 1:
            raise ValueError(f"Expected one top-tier aggregate row for {method!r} in {filename}.")
        item = record.iloc[0]
        interval = f"[{item.slope_ci95_low:.3f}, {item.slope_ci95_high:.3f}]"
        rows.append(
            f"{method.title()} & {item.market_log_loss:.4f} & {item.market_brier_sum:.4f} "
            f"& {item.calibration_slope:.3f} & {interval} " + r"\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    write_table(destination, "table2_margin_methods.tex", rows)


def generate_favourite_table(outputs: Path, destination: Path) -> None:
    filename = "favorite_longshot_bias.csv"
    data = pd.read_csv(outputs / filename)
    require_columns(
        data,
        ["tier", "league", "favorite_gap_pp", "favorite_ci95_low_pp", "favorite_ci95_high_pp",
         "longshot_gap_pp", "longshot_ci95_low_pp", "longshot_ci95_high_pp"],
        filename,
    )
    labels = [
        ("top", "All top divisions", "First divisions"),
        ("second", "All second divisions", "Second divisions"),
    ]
    rows = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Sample & Favourite gap (95\% interval) & Longshot gap (95\% interval) \\",
        r"\midrule",
    ]
    for tier, league, label in labels:
        record = data[(data["tier"] == tier) & (data["league"] == league)]
        if len(record) != 1:
            raise ValueError(f"Expected one aggregate bias row for {label!r} in {filename}.")
        item = record.iloc[0]
        favourite = (f"{item.favorite_gap_pp:.2f} "
                     f"[{item.favorite_ci95_low_pp:.2f}, {item.favorite_ci95_high_pp:.2f}]")
        longshot = (f"{item.longshot_gap_pp:.2f} "
                    f"[{item.longshot_ci95_low_pp:.2f}, {item.longshot_ci95_high_pp:.2f}]")
        rows.append(f"{label} & {favourite} & {longshot} " + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    write_table(destination, "table3_favourite_longshot.tex", rows)


def generate_model_table(outputs: Path, destination: Path) -> None:
    filename = "time_ordered_model_comparison.csv"
    data = pd.read_csv(outputs / filename)
    require_columns(data, ["model", "log_loss", "brier_sum"], filename)
    means = data.groupby("model")[["log_loss", "brier_sum"]].mean()
    order = [
        "Bookmaker odds (market)",
        "Logistic odds recalibration",
        "Logistic odds plus form",
        "Logistic odds plus extended features",
        "Logistic extended plus team identity",
        "Decision tree odds plus extended",
        "Boosting odds plus extended features",
    ]
    rows = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Forecast & Log loss & Brier score \\",
        r"\midrule",
    ]
    for model in order:
        if model not in means.index:
            raise ValueError(f"Model {model!r} is missing from {filename}.")
        item = means.loc[model]
        label = ("Decision tree odds plus extended features"
                 if model == "Decision tree odds plus extended" else model)
        rows.append(f"{label} & {item.log_loss:.4f} & {item.brier_sum:.4f} " + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    write_table(destination, "table4_models.tex", rows)


def generate_paper_tables(outputs: Path, destination: Path = DEFAULT_OUTPUT_DIR) -> None:
    """Create all manuscript tables from the analysis pipeline's saved CSV files."""
    required = [
        "cleaned_matches.csv",
        "margin_method_comparison.csv",
        "favorite_longshot_bias.csv",
        "time_ordered_model_comparison.csv",
    ]
    missing = [name for name in required if not (outputs / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing analysis outputs: " + ", ".join(missing)
            + ". Run the model stage before generating paper tables."
        )

    generate_sample_table(outputs, destination)
    generate_margin_table(outputs, destination)
    generate_favourite_table(outputs, destination)
    generate_model_table(outputs, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_paper_tables(args.output_dir, args.paper_dir)
    print(f"Generated four manuscript tables in {args.paper_dir.resolve()}.")


if __name__ == "__main__":
    main()
