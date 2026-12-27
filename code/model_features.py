"""Pre-match feature construction and time-ordered predictive model comparison."""
# Provenance: extracted/refactored from the repository's original analysis script with ChatGPT (OpenAI) assistance. Task: separate pre-match feature construction and time-ordered predictive models into a reusable module. The project author must verify the origin of the original modelling logic.
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from data_processing import OUTCOMES, SEASONS, season_label

def add_pre_match_form(data: pd.DataFrame) -> pd.DataFrame:
    """Build last-five-match team form using only fixtures on earlier dates."""
    form_cols = ["home_points5", "away_points5", "home_gd5", "away_gd5",
                 "home_winrate5", "away_winrate5", "form_points_diff", "form_gd_diff",
                 "home_gf5", "away_gf5", "home_ga5", "away_ga5",
                 "home_sot5", "away_sot5", "home_shots5", "away_shots5",
                 "home_corners5", "away_corners5", "home_cards5", "away_cards5",
                 "home_rest_days", "away_rest_days", "home_season_ppg", "away_season_ppg",
                 "home_season_gdpg", "away_season_gdpg", "home_h2h_points5", "away_h2h_points5"]
    result = data.sort_values(["date", "code", "home", "away"]).copy().reset_index(drop=True)
    for col in form_cols:
        result[col] = np.nan
    # Form histories are isolated by competition and team; update only after each date.
    histories: dict[tuple[str, str], list[dict[str, float]]] = {}
    season_histories: dict[tuple[str, str, str], list[dict[str, float]]] = {}
    h2h: dict[tuple[str, str, str], list[float]] = {}
    last_played: dict[tuple[str, str], pd.Timestamp] = {}
    for (code, date), idxs in result.groupby(["code", "date"], sort=True).groups.items():
        additions: list[tuple[tuple[str, str], tuple[float, float, float]]] = []
        for idx in idxs:
            row = result.loc[idx]
            home_hist = histories.get((code, row.home), [])[-5:]
            away_hist = histories.get((code, row.away), [])[-5:]
            def means(hist: list[dict[str, float]]) -> tuple[float, float, float]:
                if not hist:
                    return (np.nan, np.nan, np.nan)
                return tuple(float(np.mean([o[key] for o in hist])) for key in ("points", "gd", "win"))
            hp, hgd, hwr = means(home_hist)
            ap, agd, awr = means(away_hist)
            def mean_stat(hist: list[dict[str, float]], key: str) -> float:
                available = [o[key] for o in hist if np.isfinite(o[key])]
                return float(np.mean(available)) if available else np.nan
            h2h_hist = h2h.get((code, row.home, row.away), [])[-5:]
            h2h_away_hist = h2h.get((code, row.away, row.home), [])[-5:]
            hseason = season_histories.get((code, row.season, row.home), [])
            aseason = season_histories.get((code, row.season, row.away), [])
            hdate, adate = last_played.get((code, row.home)), last_played.get((code, row.away))
            hrest = (date - hdate).days if hdate is not None else np.nan
            arest = (date - adate).days if adate is not None else np.nan
            result.loc[idx, form_cols] = [
                hp, ap, hgd, agd, hwr, awr,
                hp - ap if np.isfinite(hp) and np.isfinite(ap) else np.nan,
                hgd - agd if np.isfinite(hgd) and np.isfinite(agd) else np.nan,
                mean_stat(home_hist, "gf"), mean_stat(away_hist, "gf"),
                mean_stat(home_hist, "ga"), mean_stat(away_hist, "ga"),
                mean_stat(home_hist, "sot"), mean_stat(away_hist, "sot"),
                mean_stat(home_hist, "shots"), mean_stat(away_hist, "shots"),
                mean_stat(home_hist, "corners"), mean_stat(away_hist, "corners"),
                mean_stat(home_hist, "cards"), mean_stat(away_hist, "cards"), hrest, arest,
                float(np.mean([o["points"] for o in hseason])) if hseason else np.nan,
                float(np.mean([o["points"] for o in aseason])) if aseason else np.nan,
                float(np.mean([o["gd"] for o in hseason])) if hseason else np.nan,
                float(np.mean([o["gd"] for o in aseason])) if aseason else np.nan,
                float(np.mean(h2h_hist)) if h2h_hist else np.nan,
                float(np.mean(h2h_away_hist)) if h2h_away_hist else np.nan,
            ]
            outcome = row.result
            hg, ag = (3.0, 0.0) if outcome == "H" else ((0.0, 3.0) if outcome == "A" else (1.0, 1.0))
            def numeric_stat(col: str, default=np.nan) -> float:
                return float(row[col]) if col in row.index and pd.notna(row[col]) else default
            additions.extend([
                ((code, row.home), {"points": hg, "gd": float(hg - ag), "win": float(outcome == "H"),
                                    "gf": float(row.FTHG), "ga": float(row.FTAG),
                                    "sot": numeric_stat("HST"), "shots": numeric_stat("HS"),
                                    "corners": numeric_stat("HC"), "cards": numeric_stat("HY") + numeric_stat("HR", 0)}),
                ((code, row.away), {"points": ag, "gd": float(ag - hg), "win": float(outcome == "A"),
                                    "gf": float(row.FTAG), "ga": float(row.FTHG),
                                    "sot": numeric_stat("AST"), "shots": numeric_stat("AS"),
                                    "corners": numeric_stat("AC"), "cards": numeric_stat("AY") + numeric_stat("AR", 0)}),
            ])
            h2h.setdefault((code, row.home, row.away), []).append(hg)
            h2h.setdefault((code, row.away, row.home), []).append(ag)
            last_played[(code, row.home)] = date
            last_played[(code, row.away)] = date
        for key, observation in additions:
            histories.setdefault(key, []).append(observation)
            season_histories.setdefault((key[0], row.season, key[1]), []).append(observation)
    result["odds_logit_HD"] = np.log(result.pH / result.pA)
    result["odds_logit_DA"] = np.log(result.pD / result.pA)
    return result

def run_model_comparison(data: pd.DataFrame) -> pd.DataFrame:
    """Expanding-window season validation for top-tier matches only."""
    top = add_pre_match_form(data[data.tier == "top"].copy())
    odds_features = ["odds_logit_HD", "odds_logit_DA"]
    form_features = ["home_points5", "away_points5", "home_gd5", "away_gd5",
                     "home_winrate5", "away_winrate5", "form_points_diff", "form_gd_diff"]
    extended_features = form_features + [
        "home_gf5", "away_gf5", "home_ga5", "away_ga5", "home_sot5", "away_sot5",
        "home_shots5", "away_shots5", "home_corners5", "away_corners5", "home_cards5",
        "away_cards5", "home_rest_days", "away_rest_days", "home_season_ppg", "away_season_ppg",
        "home_season_gdpg", "away_season_gdpg", "home_h2h_points5", "away_h2h_points5",
    ]
    records = []
    seasons = [season_label(s) for s in SEASONS]
    models = {
        "Logistic odds recalibration": (make_pipeline(SimpleImputer(strategy="median"),
                                                       LogisticRegression(max_iter=1500)), odds_features),
        "Logistic odds plus form": (make_pipeline(SimpleImputer(strategy="median"),
                                                   LogisticRegression(max_iter=1500)), odds_features + form_features),
        "Logistic odds plus extended features": (make_pipeline(SimpleImputer(strategy="median"),
                                                                 LogisticRegression(max_iter=1500)), odds_features + extended_features),
        "Logistic extended plus team identity": (make_pipeline(
            ColumnTransformer([("numeric", SimpleImputer(strategy="median"), odds_features + extended_features),
                               ("teams", OneHotEncoder(handle_unknown="ignore"), ["home", "away"])]),
            LogisticRegression(max_iter=2000)), odds_features + extended_features + ["home", "away"]),
        "Decision tree odds plus extended": (make_pipeline(SimpleImputer(strategy="median"),
                                                            DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                                                                   random_state=2026)), odds_features + extended_features),
        "Boosting odds plus extended features": (make_pipeline(SimpleImputer(strategy="median"),
                                                   HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06,
                                                                                  max_leaf_nodes=15,
                                                                                  l2_regularization=2.0,
                                                                                  random_state=2026)), odds_features + extended_features),
    }
    for test_i in range(2, len(seasons)):
        train = top[top.season.isin(seasons[:test_i])]
        test = top[top.season == seasons[test_i]]
        if train.empty or test.empty:
            continue
        y_train = train.result
        y_test = test.result
        market_probs = test[["pH", "pD", "pA"]].to_numpy()
        y_idx = np.array([OUTCOMES.index(v) for v in y_test])
        actual = np.eye(3)[y_idx]
        records.append({"test_season": seasons[test_i], "training_seasons": ", ".join(seasons[:test_i]),
                        "model": "Bookmaker odds (market)", "matches": len(test),
                        "log_loss": float(-np.log(np.clip(market_probs[np.arange(len(test)), y_idx], 1e-15, 1)).mean()),
                        "brier_sum": np.square(actual - market_probs).sum(axis=1).mean()})
        for name, (model, features) in models.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(train[features], y_train)
            probs = model.predict_proba(test[features])
            model_classes = list(model[-1].classes_)
            probs = probs[:, [model_classes.index(label) for label in OUTCOMES]]
            records.append({"test_season": seasons[test_i], "training_seasons": ", ".join(seasons[:test_i]),
                            "model": name, "matches": len(test),
                            "log_loss": float(-np.log(np.clip(probs[np.arange(len(test)),
                                                        [OUTCOMES.index(v) for v in y_test]], 1e-15, 1)).mean()),
                            "brier_sum": np.square(actual - probs).sum(axis=1).mean()})
    return pd.DataFrame(records)