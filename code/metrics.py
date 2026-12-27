"""Descriptive calibration metrics, bootstrap inference and robustness tables."""
# Provenance: extracted/refactored from the repository's original analysis script with ChatGPT (OpenAI) assistance. Task: separate calibration metrics, bootstrap inference and margin-method comparisons into a reusable module. The project author must verify the origin of the original analysis logic.
import numpy as np
import pandas as pd

from data_processing import OUTCOMES, PROBABILITY_COLUMNS

def summarize_group(g: pd.DataFrame, pcols: list[str] | None = None) -> dict:
    p = g[pcols or PROBABILITY_COLUMNS["proportional"]].to_numpy()
    y = g["result"].to_numpy()
    y_idx = np.array([OUTCOMES.index(v) for v in y])
    actual = np.eye(3)[y_idx]
    fav_idx = p.argmax(axis=1)
    long_idx = p.argmin(axis=1)
    rows = np.arange(len(g))
    return {
        "matches": len(g),
        "overround_mean_pct": 100 * g["overround"].mean(),
        "market_log_loss": float(-np.log(np.clip(p[np.arange(len(g)), y_idx], 1e-15, 1)).mean()),
        "market_brier_sum": np.square(actual - p).sum(axis=1).mean(),
        "favorite_expected_win_pct": 100 * p[rows, fav_idx].mean(),
        "favorite_actual_win_pct": 100 * actual[rows, fav_idx].mean(),
        "favorite_actual_minus_expected_pp": 100 * (actual[rows, fav_idx] - p[rows, fav_idx]).mean(),
        "longshot_expected_win_pct": 100 * p[rows, long_idx].mean(),
        "longshot_actual_win_pct": 100 * actual[rows, long_idx].mean(),
        "longshot_actual_minus_expected_pp": 100 * (actual[rows, long_idx] - p[rows, long_idx]).mean(),
    }

def grouped_metrics(data: pd.DataFrame, keys: list[str], pcols: list[str] | None = None) -> pd.DataFrame:
    records = []
    for group_key, g in data.groupby(keys, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        records.append({**dict(zip(keys, group_key)), **summarize_group(g, pcols)})
    return pd.DataFrame(records)

def calibration_bins(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    records = []
    for group_key, g in data.groupby(keys, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        p = g[["pH", "pD", "pA"]].to_numpy()
        y = g["result"].to_numpy()
        for outcome_i, outcome in enumerate(OUTCOMES):
            event_p = p[:, outcome_i]
            bins = pd.qcut(event_p, q=10, labels=False, duplicates="drop")
            actual = (y == outcome).astype(int)
            temp = pd.DataFrame({"bin": bins, "p": event_p, "y": actual})
            for bin_id, b in temp.groupby("bin", observed=True):
                records.append({**dict(zip(keys, group_key)), "outcome": outcome,
                                "probability_decile": int(bin_id) + 1, "events": len(b),
                                "mean_implied_pct": 100 * b.p.mean(),
                                "observed_frequency_pct": 100 * b.y.mean(),
                                "observed_minus_implied_pp": 100 * (b.y.mean() - b.p.mean())})
    return pd.DataFrame(records)

def bootstrap_bias(data: pd.DataFrame, reps: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    records = []
    groups = list(data.groupby(["tier", "league"], sort=True))
    groups += [(('top', 'All top divisions'), data[data.tier == "top"]),
               (('second', 'All second divisions'), data[data.tier == "second"])]
    for keys, g in groups:
        if len(g) < 2:
            continue
        p = g[["pH", "pD", "pA"]].to_numpy()
        actual = np.eye(3)[[OUTCOMES.index(v) for v in g.result]]
        ix = np.arange(len(g))
        f = p[ix, p.argmax(axis=1)]
        fa = actual[ix, p.argmax(axis=1)]
        l = p[ix, p.argmin(axis=1)]
        la = actual[ix, p.argmin(axis=1)]
        fd, ld = fa - f, la - l
        boot_f, boot_l = [], []
        for _ in range(reps):
            sample = rng.integers(0, len(g), len(g))
            boot_f.append(fd[sample].mean())
            boot_l.append(ld[sample].mean())
        records.append({"tier": keys[0], "league": keys[1], "matches": len(g),
                        "favorite_gap_pp": 100 * fd.mean(),
                        "favorite_ci95_low_pp": 100 * np.quantile(boot_f, .025),
                        "favorite_ci95_high_pp": 100 * np.quantile(boot_f, .975),
                        "longshot_gap_pp": 100 * ld.mean(),
                        "longshot_ci95_low_pp": 100 * np.quantile(boot_l, .025),
                        "longshot_ci95_high_pp": 100 * np.quantile(boot_l, .975)})
    return pd.DataFrame(records)

def fit_calibration_slope(prob: np.ndarray, event: np.ndarray) -> tuple[float, float]:
    """Logistic calibration regression: event ~ intercept + slope * logit(market p)."""
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    x = np.column_stack([np.ones(len(p)), np.log(p / (1 - p))])
    beta = np.array([0.0, 1.0])
    for _ in range(40):
        fitted = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        weight = fitted * (1 - fitted)
        information = x.T @ (weight[:, None] * x) + np.eye(2) * 1e-9
        step = np.linalg.solve(information, x.T @ (event - fitted))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[0]), float(beta[1])

def calibration_slope_regression(data: pd.DataFrame, reps: int = 500) -> pd.DataFrame:
    """Estimate market calibration slope and bootstrap by whole match clusters."""
    rng = np.random.default_rng(8086)
    groups = list(data.groupby(["tier", "league"], sort=True))
    groups += [(('top', 'All top divisions'), data[data.tier == "top"]),
               (('second', 'All second divisions'), data[data.tier == "second"])]
    records = []
    for keys, g in groups:
        if len(g) < 2:
            continue
        prob = g[["pH", "pD", "pA"]].to_numpy()
        actual = np.eye(3)[[OUTCOMES.index(v) for v in g.result]]
        alpha, slope = fit_calibration_slope(prob.ravel(), actual.ravel())
        boot = np.empty(reps)
        for rep in range(reps):
            sample = rng.integers(0, len(g), len(g))
            boot[rep] = fit_calibration_slope(prob[sample].ravel(), actual[sample].ravel())[1]
        # Center the bootstrap distribution at H0 (slope=1) before computing a two-sided p-value.
        null_boot = boot - slope + 1.0
        p_raw = (1 + np.sum(np.abs(null_boot - 1.0) >= abs(slope - 1.0))) / (reps + 1)
        records.append({"tier": keys[0], "league": keys[1], "matches": len(g),
                        "intercept": alpha, "calibration_slope": slope,
                        "slope_ci95_low": np.quantile(boot, .025),
                        "slope_ci95_high": np.quantile(boot, .975), "p_unadjusted": p_raw})
    result = pd.DataFrame(records)
    result["p_holm_within_tier"] = np.nan
    for tier in ("top", "second"):
        mask = (result.tier == tier) & ~result.league.str.startswith("All ")
        indices = result.index[mask]
        ordered = result.loc[indices, "p_unadjusted"].sort_values()
        m = len(ordered)
        adjusted = np.maximum.accumulate([(m - rank) * p for rank, p in enumerate(ordered, start=1)])
        adjusted = np.minimum(adjusted, 1.0)
        result.loc[ordered.index, "p_holm_within_tier"] = adjusted
    return result

def margin_method_comparison(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for method, pcols in PROBABILITY_COLUMNS.items():
        for (tier, country, league), g in data.groupby(["tier", "country", "league"], sort=True):
            records.append({"margin_method": method, "tier": tier, "country": country,
                            "league": league, **summarize_group(g, pcols)})
        for tier, g in data.groupby("tier", sort=True):
            p = g[pcols].to_numpy()
            actual = np.eye(3)[[OUTCOMES.index(v) for v in g.result]]
            alpha, slope = fit_calibration_slope(p.ravel(), actual.ravel())
            rng = np.random.default_rng(4400 + len(method) + len(tier))
            boot = np.empty(500)
            for rep in range(len(boot)):
                sample = rng.integers(0, len(g), len(g))
                boot[rep] = fit_calibration_slope(p[sample].ravel(), actual[sample].ravel())[1]
            p_raw = (1 + np.sum(np.abs(boot - slope) >= abs(slope - 1.0))) / (len(boot) + 1)
            rows = np.arange(len(g))
            fav, long = p.argmax(axis=1), p.argmin(axis=1)
            records.append({"margin_method": method, "tier": tier, "country": "All",
                            "league": "All divisions in tier", "matches": len(g),
                            "market_log_loss": float(-np.log(np.clip(p[rows, [OUTCOMES.index(v) for v in g.result]], 1e-15, 1)).mean()),
                            "market_brier_sum": np.square(actual - p).sum(axis=1).mean(),
                            "favorite_actual_minus_expected_pp": 100 * (actual[rows, fav] - p[rows, fav]).mean(),
                            "longshot_actual_minus_expected_pp": 100 * (actual[rows, long] - p[rows, long]).mean(),
                            "calibration_slope": slope, "calibration_intercept": alpha,
                            "slope_ci95_low": np.quantile(boot, .025),
                            "slope_ci95_high": np.quantile(boot, .975), "slope_p_unadjusted": p_raw})
    return pd.DataFrame(records)
