"""Presentation figures generated from saved analysis tables."""
# Provenance: refactored from the repository's original analysis script with ChatGPT (OpenAI) assistance. Task: move the calibration plot into a dedicated figure-generation module.
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from data_processing import OUTCOMES

def save_reliability_plot(bins: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    top = bins[bins.tier == "top"]
    leagues = ["Premier League", "Bundesliga", "Serie A", "La Liga", "Ligue 1"]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharex=True, sharey=True)
    colors = {"H": "#2563eb", "D": "#d97706", "A": "#059669"}
    for ax, league in zip(axes, leagues):
        sub = top[top.league == league]
        ax.plot([0, 1], [0, 1], color="#6b7280", linestyle="--", linewidth=1)
        for outcome in OUTCOMES:
            curve = sub[sub.outcome == outcome].sort_values("probability_decile")
            ax.plot(curve.mean_implied_pct / 100, curve.observed_frequency_pct / 100,
                    marker="o", markersize=3, linewidth=1.5, color=colors[outcome], label=outcome)
        ax.set_title(league, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
        ax.set_xlabel("Implied probability")
    axes[0].set_ylabel("Observed frequency")
    axes[-1].legend(title="Outcome", loc="upper left", fontsize=8)
    fig.suptitle("Closing odds calibration by outcome (top divisions, 2019/20–2024/25)", y=1.03)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
