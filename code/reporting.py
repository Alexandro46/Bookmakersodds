"""Write the reproducible narrative summary from generated model tables."""
# Provenance: drafted/refactored with ChatGPT (OpenAI) assistance. Task: isolate narrative report creation from the main analysis pipeline using the project's existing result tables.
from pathlib import Path
import pandas as pd

from metrics import summarize_group


def write_analysis_report(
    data: pd.DataFrame,
    overall: pd.DataFrame,
    bias: pd.DataFrame,
    slope_results: pd.DataFrame,
    margin_results: pd.DataFrame,
    models: pd.DataFrame,
    output_path: Path,
) -> None:
    top = overall[overall.tier == "top"]
    second = overall[overall.tier == "second"]
    total_top = int(top.matches.sum())
    total_second = int(second.matches.sum())
    pooled_top_bias = bias[bias.league == "All top divisions"].iloc[0]
    pooled_top_slope = slope_results[slope_results.league == "All top divisions"].iloc[0]

    model_means = models.groupby("model")[["log_loss", "brier_sum"]].mean()
    best_model = model_means.loc[model_means.log_loss.idxmin()]
    raw_model = model_means.loc["Bookmaker odds (market)"]

    pooled_margin = margin_results[
        (margin_results.tier == "top")
        & (margin_results.league == "All divisions in tier")
    ]
    method_slope_range = (
        pooled_margin.calibration_slope.min(),
        pooled_margin.calibration_slope.max(),
    )
    method_ll_range = (
        pooled_margin.market_log_loss.min(),
        pooled_margin.market_log_loss.max(),
    )

    report = [
        "# Football betting odds analysis\n",
        "## Scope and method\n",
        f"The analysis includes {total_top:,} top-division matches and {total_second:,} second-division matches with a full-time result and valid closing average odds. It covers 2019/20–2024/25 for England, Germany, Italy, Spain and France. The first divisions are the proposal's primary sample; second divisions are reported separately.\n",
        "For each match, inverse closing average odds (AvgCH, AvgCD, AvgCA) were converted to probabilities using proportional, additive, power and Shin margin-removal methods. Log loss and multiclass Brier score assess probability accuracy. Favourite and longshot gaps compare the realized result rate with the adjusted market probability for the most and least likely outcomes in each match. Confidence intervals use a match-level bootstrap.\n",
        "## Initial findings\n",
        f"Across the {total_top:,} top-division matches, the weighted market log loss is {summarize_group(data[data.tier == 'top'])['market_log_loss']:.3f} and the multiclass Brier score is {summarize_group(data[data.tier == 'top'])['market_brier_sum']:.3f}. For the {total_second:,} second-division matches, these are {summarize_group(data[data.tier == 'second'])['market_log_loss']:.3f} and {summarize_group(data[data.tier == 'second'])['market_brier_sum']:.3f}.\n",
        f"Pooled top-tier favourites have an actual-minus-expected win gap of {pooled_top_bias.favorite_gap_pp:.2f} percentage points (match-bootstrap 95% interval {pooled_top_bias.favorite_ci95_low_pp:.2f} to {pooled_top_bias.favorite_ci95_high_pp:.2f}). The longshot gap is {pooled_top_bias.longshot_gap_pp:.2f} points (95% interval {pooled_top_bias.longshot_ci95_low_pp:.2f} to {pooled_top_bias.longshot_ci95_high_pp:.2f}). Interpret the intervals before drawing conclusions.\n",
        f"The pooled top-tier calibration regression estimates a slope of {pooled_top_slope.calibration_slope:.3f} (match-bootstrap 95% interval {pooled_top_slope.slope_ci95_low:.3f} to {pooled_top_slope.slope_ci95_high:.3f}). A slope above 1 indicates observed outcome probabilities are more extreme than the market probabilities imply under this calibration specification.\n",
        "## Robustness checks\n",
        f"For the top divisions, the four margin-removal methods produce log loss between {method_ll_range[0]:.3f} and {method_ll_range[1]:.3f}, while calibration slopes range from {method_slope_range[0]:.3f} to {method_slope_range[1]:.3f}. See margin_method_comparison.csv for league- and method-specific estimates.\n",
        "League-level calibration-slope tests use match-bootstrap p-values and Holm correction across the five leagues separately within each tier. Use adjusted p-values for league-level significance claims.\n",
        f"Across the time-ordered test seasons, {model_means.log_loss.idxmin()} has the lowest mean log loss ({best_model.log_loss:.3f}); raw bookmaker odds average {raw_model.log_loss:.3f}. See time_ordered_model_comparison.csv for per-season results.\n",
        "## Reading the results\n",
        "A positive favourite gap means favourites won more often than their margin-adjusted probabilities implied; a negative longshot gap means the least likely outcomes occurred less often than implied. These are descriptive patterns and do not establish why any pricing difference occurs. Check confidence intervals and adjusted p-values before describing a gap as statistically distinguishable from zero.\n",
        "Lower log loss and Brier score indicate better probabilistic forecasts. Reliability bins compare observed frequencies with implied probabilities by outcome and probability range.\n",
        "## Predictive model comparison\n",
        "The expanding-window comparison uses only top-division matches. It trains on earlier full seasons and tests on the next season. The models compare bookmaker odds, logistic recalibration, odds with recent team form, a decision tree and histogram gradient boosting. Historical performance features are formed from matches earlier than the prediction date. Lower out-of-sample log loss and Brier score are better. These are initial models, not an exhaustive feature search.\n",
        "## Data checks and limitations\n",
        "See data_quality_by_season.csv for source row counts, valid results, usable closing odds and duplicate-fixture checks. Raw downloads are preserved in data/football_data/raw. Observations without a recognized result, valid closing average odds, team names or parseable dates are excluded from the odds-analysis sample.\n",
        "## Output files\n",
        "- calibration_by_league.csv and calibration_by_league_season.csv: overall and seasonal probability metrics.\n",
        "- reliability_bins_by_league.csv: decile calibration data.\n",
        "- favorite_longshot_bias.csv and calibration_slope_regression.csv: favourite/longshot gaps and calibration-slope regressions, with match-bootstrap intervals.\n",
        "- margin_method_comparison.csv: sensitivity to alternative margin-removal methods.\n",
        "- time_ordered_model_comparison.csv: out-of-sample metrics by test season and model.\n",
        "- data_quality_by_season.csv: input coverage and exclusions.\n",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(report), encoding="utf-8")
