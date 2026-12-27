"""Source-data loading, validation and bookmaker margin removal.
# Provenance: extracted/refactored from the repository's original analysis script with ChatGPT (OpenAI) assistance. Task: separate raw-data loading, validation and bookmaker margin-removal functions into a reusable module. The project author must verify the origin of the original analysis logic.

This module is shared by the cleaning and analysis stages.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425"]
LEAGUES = {
    "E0": ("England", "Premier League", "top"),
    "E1": ("England", "Championship", "second"),
    "D1": ("Germany", "Bundesliga", "top"),
    "D2": ("Germany", "2. Bundesliga", "second"),
    "I1": ("Italy", "Serie A", "top"),
    "I2": ("Italy", "Serie B", "second"),
    "SP1": ("Spain", "La Liga", "top"),
    "SP2": ("Spain", "Segunda División", "second"),
    "F1": ("France", "Ligue 1", "top"),
    "F2": ("France", "Ligue 2", "second"),
}
ODDS = ["AvgCH", "AvgCD", "AvgCA"]
OUTCOMES = ["H", "D", "A"]
PROBABILITY_COLUMNS = {
    "proportional": ["pH", "pD", "pA"],
    "additive": ["pH_add", "pD_add", "pA_add"],
    "power": ["pH_power", "pD_power", "pA_power"],
    "shin": ["pH_shin", "pD_shin", "pA_shin"],
}

def season_label(code: str) -> str:
    return f"20{code[:2]}/20{code[2:]}"

def load_matches(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    matches, audit = [], []
    for season in SEASONS:
        for code, (country, league_name, tier) in LEAGUES.items():
            path = input_dir / season / f"{code}.csv"
            df = pd.read_csv(path, encoding="latin1", low_memory=False)
            required = ["Date", "HomeTeam", "AwayTeam", "FTR", *ODDS]
            missing_columns = [c for c in required if c not in df.columns]
            if missing_columns:
                raise ValueError(f"{path} is missing required columns: {missing_columns}")
            odds = df[ODDS].apply(pd.to_numeric, errors="coerce")
            valid_result = df["FTR"].isin(OUTCOMES)
            valid_odds = odds.notna().all(axis=1) & (odds > 1).all(axis=1)
            audit.append({
                "season": season_label(season), "code": code, "country": country,
                "league": league_name, "tier": tier, "rows": len(df),
                "valid_results": int(valid_result.sum()),
                "complete_valid_avg_closing_odds": int(valid_odds.sum()),
                "missing_or_invalid_closing_odds": int((~valid_odds).sum()),
                "duplicate_date_home_away": int(df.duplicated(["Date", "HomeTeam", "AwayTeam"]).sum()),
                "missing_home_away_team": int(df[["HomeTeam", "AwayTeam"]].isna().any(axis=1).sum()),
            })
            keep = valid_result & valid_odds & df[["HomeTeam", "AwayTeam"]].notna().all(axis=1)
            part = pd.DataFrame({
                "date": pd.to_datetime(df.loc[keep, "Date"], dayfirst=True, errors="coerce"),
                "home": df.loc[keep, "HomeTeam"].astype(str),
                "away": df.loc[keep, "AwayTeam"].astype(str),
                "result": df.loc[keep, "FTR"].astype(str),
                "oh": odds.loc[keep, "AvgCH"].astype(float),
                "od": odds.loc[keep, "AvgCD"].astype(float),
                "oa": odds.loc[keep, "AvgCA"].astype(float),
                **{col: pd.to_numeric(df.loc[keep, col], errors="coerce") if col in df.columns
                   else np.nan for col in ["FTHG", "FTAG", "HST", "HS", "HC", "HY", "HR",
                                           "AST", "AS", "AC", "AY", "AR"]},
                "season": season_label(season), "season_code": season,
                "code": code, "country": country, "league": league_name, "tier": tier,
            })
            part = part.dropna(subset=["date"])
            matches.append(part)
    data = pd.concat(matches, ignore_index=True)
    inv = 1 / data[["oh", "od", "oa"]].to_numpy()
    data[["pH", "pD", "pA"]] = inv / inv.sum(axis=1, keepdims=True)
    data["overround"] = inv.sum(axis=1) - 1
    data[["pH_add", "pD_add", "pA_add"]] = additive_probabilities(inv)
    power = np.array([power_probabilities(row) for row in inv])
    shin = np.array([shin_probabilities(row) for row in inv])
    data[["pH_power", "pD_power", "pA_power"]] = power
    data[["pH_shin", "pD_shin", "pA_shin"]] = shin
    return data, pd.DataFrame(audit)

def additive_probabilities(q: np.ndarray) -> np.ndarray:
    """Remove the overround additively, flooring rare negative values at 1e-12.

    The raw additive formula can yield negative implied probabilities for
    extreme longshots. Flooring and row-wise renormalisation keep the result
    on the probability simplex; this convention is also used in the robustness
    implementation.
    """
    p = q - (q.sum(axis=1, keepdims=True) - 1.0) / q.shape[1]
    p = np.clip(p, 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)

def power_probabilities(q: np.ndarray) -> np.ndarray:
    from scipy.optimize import brentq
    exponent = brentq(lambda b: np.power(q, b).sum() - 1.0, 0.01, 50.0)
    p = np.power(q, exponent)
    return p / p.sum()

def shin_probabilities(q: np.ndarray) -> np.ndarray:
    from scipy.optimize import brentq
    total = q.sum()
    if total <= 1.0:
        return q / total
    def probs(z: float) -> np.ndarray:
        radicand = np.maximum(z * z + 4 * (1 - z) * np.square(q) / total, 0)
        return 2 * np.square(q) / (total * (np.sqrt(radicand) + z))
    z = brentq(lambda value: probs(value).sum() - 1.0, 0.0, 1.0)
    p = probs(z)
    return p / p.sum()


PROBABILITY_COLUMNS = {
    "proportional": ["pH", "pD", "pA"],
    "additive": ["pH_add", "pD_add", "pA_add"],
    "power": ["pH_power", "pD_power", "pA_power"],
    "shin": ["pH_shin", "pD_shin", "pA_shin"],
}
