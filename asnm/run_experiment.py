"""Tune, evaluate and save the regime-transition experiment."""
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .msar import Update, filtered_paths, fit_models, forecast_scores, oracle_paths


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "independent"
TRAIN = 300
BREAK = 400
LENGTH = 470
POST = 40
VALIDATION_SEEDS = range(1000, 1032)
TEST_SEEDS = range(2000, 2100)
P0 = np.array([[0.95, 0.05], [0.05, 0.95]])
P1 = np.array([[0.75, 0.25], [0.25, 0.75]])
FIXED = Update("fixed")
AR = Update("ar")
DECAYS = (0.80, 0.90, 0.95, 0.97, 0.99)
WINDOWS = (8, 16, 32, 64)
PRIORS = (2, 10, 30, 60)
HORIZONS = (1, 4)
STABILITY_LIMIT = 1.02


def simulate_scenarios(seed, include_variance=False):
    # Share innovations and uniforms across scenarios for a paired comparison.
    rng = np.random.default_rng(seed)
    burn = 200
    innovations = rng.standard_normal(LENGTH + burn)
    uniforms = rng.random(LENGTH + burn)
    scenarios = ["stable", "shift"]
    if include_variance:
        scenarios.append("variance")
    data = {}
    for scenario in scenarios:
        path = np.broadcast_to(P0, (LENGTH + burn, 2, 2)).copy()
        noise = np.full(LENGTH + burn, 0.75)
        if scenario == "shift":
            path[BREAK + burn:] = P1
        elif scenario == "variance":
            noise[BREAK + burn:BREAK + burn + POST] *= 2
        state = int(uniforms[0] < 0.5)
        y = np.zeros(LENGTH + burn)
        for t in range(1, len(y)):
            state = int(uniforms[t] >= path[t, state, 0])
            y[t] = (-1 if state == 0 else 1) + 0.4 * y[t - 1] + noise[t] * innovations[t]
        data[scenario] = (y[burn:], path[burn:])
    return data


def candidates():
    return [
        *[Update("discount", strength, decay) for strength in PRIORS for decay in DECAYS],
        *[Update("window", strength, window=window) for strength in PRIORS for window in WINDOWS],
    ]


def score_update(y, train_end, model, update, origins, horizon, intervals=False):
    alpha, transition = filtered_paths(y[:origins[-1] + 1], train_end, model, update)
    positions = origins - (train_end - 1)
    scores = forecast_scores(y, origins, alpha[positions], transition[positions], model,
                             horizon, intervals=intervals)
    return scores, transition[positions]


def tune_synthetic():
    print("Validation on independent synthetic seeds", flush=True)
    origins = np.arange(BREAK, BREAK + POST)
    search = candidates()
    scores = np.zeros((2, len(search) + 1))
    for seed in VALIDATION_SEEDS:
        data = simulate_scenarios(seed)
        _, model = fit_models(data["stable"][0][:TRAIN])
        for i, scenario in enumerate(("stable", "shift")):
            y, _ = data[scenario]
            for j, rule in enumerate([FIXED, *search]):
                values, _ = score_update(y, TRAIN, model, rule, origins, 4)
                scores[i, j] += values["crps"].mean()
    losses = scores[:, 1:] / scores[:, :1]
    best_rules = []
    for name in ("discount", "window"):
        pool = [i for i, rule in enumerate(search) if rule.name == name]
        eligible = [i for i in pool if losses[0, i] <= STABILITY_LIMIT]
        # Rank by post-break CRPS subject to the stable tolerance on validation.
        best = min(eligible or pool, key=lambda i: (losses[1, i], losses[0, i]))
        best_rules.append(search[best])
    tuning = pd.DataFrame([
        {**asdict(rule), "stable_relative_crps": losses[0, i], "shift_relative_crps": losses[1, i],
         "passes_stability": bool(losses[0, i] <= STABILITY_LIMIT),
         "selected": rule in best_rules}
        for i, rule in enumerate(search)
    ])
    return best_rules, tuning


def baseline_rules(discount, window):
    return [AR, FIXED, Update("cumulative", discount.prior_strength), window, discount]


def rolling_origins(fit_end, target_stop, horizon):
    """Start after selection is complete and keep targets within the split."""
    return np.arange(fit_end - 1, target_stop - horizon)


def evaluate_synthetic(rules):
    print("Test on 100 synthetic seeds", flush=True)
    forecasts = []
    for seed in TEST_SEEDS:
        scenarios = simulate_scenarios(seed, include_variance=True)
        ar, msar = fit_models(scenarios["stable"][0][:TRAIN])
        for scenario, (y, schedule) in scenarios.items():
            max_origin = len(y) - max(HORIZONS) - 1
            origins = np.arange(TRAIN - 1, max_origin + 1)
            paths = oracle_paths(y, TRAIN, msar, schedule)
            for rule in [*rules, Update("oracle")]:
                model = ar if rule.name == "ar" else msar
                if rule.name == "oracle":
                    alpha = paths[:len(origins)]
                    transition = schedule[origins]
                else:
                    alpha, transition = filtered_paths(y[:origins[-1] + 1], TRAIN, model, rule)
                for horizon in HORIZONS:
                    scores = forecast_scores(
                        y, origins, alpha, transition, model, horizon,
                        oracle_schedule=schedule if rule.name == "oracle" else None,
                    )
                    forecast = pd.DataFrame(scores).assign(
                        scenario=scenario, seed=seed, model=rule.name, horizon=horizon,
                        origin=origins, offset=origins - BREAK,
                    )
                    if rule.name != "ar":
                        forecast["p00"] = transition[:, 0, 0]
                        forecast["p11"] = transition[:, 1, 1]
                        forecast["transition_error"] = np.linalg.norm(
                            transition - schedule[origins], axis=(1, 2)
                        )
                    forecasts.append(forecast)
        if (seed - TEST_SEEDS.start + 1) % 25 == 0:
            print(f"  {seed - TEST_SEEDS.start + 1}/100", flush=True)
    return pd.concat(forecasts, ignore_index=True)


def run_gdp():
    file = ROOT / "data" / "GDPC1.csv"
    data = pd.read_csv(file, parse_dates=["observation_date"])
    periods = pd.PeriodIndex(data.observation_date, freq="Q")
    if not periods.equals(pd.period_range(periods[0], periods[-1], freq="Q")):
        raise ValueError("GDPC1 must contain one consecutive observation per quarter")
    values = data.GDPC1.to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("GDPC1 must contain positive, finite levels")
    quarters = periods[1:]
    y = 100 * np.diff(np.log(values))
    # A test forecast can use the selected hyperparameters only after validation.
    train_end = int((quarters <= pd.Period("1989Q4")).sum())
    validation_end = int((quarters <= pd.Period("2005Q4")).sum())
    test_end = int((quarters <= pd.Period("2025Q4")).sum())
    ar, msar = fit_models(y[:train_end])
    h = 4
    validation_origins = rolling_origins(train_end, validation_end, h)
    grid = []
    for rule in candidates():
        scores, _ = score_update(y, train_end, msar, rule, validation_origins, h)
        grid.append({"rule": rule, "crps": float(scores["crps"].mean())})
    selected = [min((row for row in grid if row["rule"].name == name),
                    key=lambda row: row["crps"])["rule"] for name in ("discount", "window")]
    tuning = pd.DataFrame([
        {**asdict(row["rule"]), "validation_crps": row["crps"], "selected": row["rule"] in selected}
        for row in grid
    ])
    frames = []
    for rule in baseline_rules(*selected):
        model = ar if rule.name == "ar" else msar
        for horizon in HORIZONS:
            origins = rolling_origins(validation_end, test_end, horizon)
            score, transition = score_update(y, train_end, model, rule, origins, horizon, intervals=True)
            frame = pd.DataFrame(score).assign(
                model=rule.name, horizon=horizon, origin=quarters[origins].astype(str),
                target=quarters[origins + horizon].astype(str),
            )
            if rule.name != "ar":
                frame["p00"] = transition[:, 0, 0]
                frame["p11"] = transition[:, 1, 1]
            frames.append(frame)
    fit = {
        "data_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "train": [str(quarters[0]), str(quarters[train_end - 1])],
        "validation": [str(quarters[train_end]), str(quarters[validation_end - 1])],
        "test": [str(quarters[validation_end]), str(quarters[test_end - 1])],
        "validation_origins_h4": len(validation_origins),
        "msar": {"intercept": msar.intercept.tolist(), "phi": msar.phi, "sigma": msar.sigma,
                 "transition": msar.transition.tolist(), "filtered": msar.filtered.tolist(),
                 "train_loglik": msar.train_loglik},
        "ar": {"intercept": ar.intercept.tolist(), "phi": ar.phi, "sigma": ar.sigma},
        "updates": [asdict(rule) for rule in baseline_rules(*selected)],
    }
    return pd.concat(frames, ignore_index=True), tuning, fit


def summarize_scores(scores, keys):
    return scores.groupby(keys, sort=False).agg(
        crps=("crps", "mean"), mae=("absolute_error", "mean"),
        coverage90=("covered90", "mean"), observations=("crps", "size"),
    ).reset_index()


def bootstrap_differences(scores, group, index, baseline="fixed", block=1):
    """Use paired independent seeds or circular blocks of paired time indices."""
    rng = np.random.default_rng(94128)
    rows = []
    for labels, frame in scores.groupby(group, sort=False):
        paired = frame.groupby([index, "model"]).crps.mean().unstack("model")
        if paired.isna().any().any():
            raise ValueError("Models must be evaluated at the same origins")
        n = len(paired)
        starts = rng.integers(n, size=(4000, int(np.ceil(n / block))))
        indices = ((starts[..., None] + np.arange(block)) % n).reshape(4000, -1)[:, :n]
        for model in paired.columns:
            errors = paired[model].to_numpy() - paired[baseline].to_numpy()
            lower, upper = np.quantile(errors[indices].mean(axis=1), [0.025, 0.975])
            rows.append(dict(
                zip(group, labels if isinstance(labels, tuple) else (labels,)),
                model=model, reference=baseline, mean_delta=errors.mean(),
                ci_lower=lower, ci_upper=upper, paired_units=n,
                relative_delta=errors.mean() / paired[baseline].mean(),
            ))
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    selected, validation = tune_synthetic()
    rules = baseline_rules(*selected)
    synthetic = evaluate_synthetic(rules)
    print("GDP rolling-origin evaluation", flush=True)
    gdp, gdp_validation, gdp_fit = run_gdp()
    after_break = synthetic.loc[synthetic.offset.between(0, POST - 1)]
    synthetic_keys = ["scenario", "horizon"]
    gdp_keys = ["horizon"]
    synthetic_ci = bootstrap_differences(after_break, synthetic_keys, "seed")
    gdp_ci = bootstrap_differences(gdp, gdp_keys, "target", block=8)
    comparisons = pd.concat([
        bootstrap_differences(after_break, synthetic_keys, "seed", baseline=baseline)
        for baseline in ("cumulative", "window")
    ], ignore_index=True)
    comparisons = comparisons.loc[comparisons.model == "discount"]
    gdp_comparisons = pd.concat([
        bootstrap_differences(gdp, gdp_keys, "target", baseline=baseline, block=8)
        for baseline in ("cumulative", "window")
    ], ignore_index=True)
    gdp_comparisons = gdp_comparisons.loc[gdp_comparisons.model == "discount"]
    tables = {
        "synthetic_validation.csv": validation,
        "synthetic_summary.csv": summarize_scores(after_break, [*synthetic_keys, "model"]),
        "synthetic_ci.csv": pd.concat([synthetic_ci, comparisons], ignore_index=True),
        "synthetic_scores.csv.gz": synthetic,
        "gdp_validation.csv": gdp_validation,
        "gdp_summary.csv": summarize_scores(gdp, ["horizon", "model"]),
        "gdp_ci.csv": pd.concat([gdp_ci, gdp_comparisons], ignore_index=True),
        "gdp_scores.csv": gdp,
    }
    for name, frame in tables.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(RESULTS / name, index=False, float_format="%.10g", compression=compression)
    config = {
        "synthetic": {"train_observations": TRAIN, "total_observations": LENGTH,
                      "break_index_zero_based": BREAK, "post_break_origins": POST,
                      "validation_seeds": list(VALIDATION_SEEDS), "test_seeds": list(TEST_SEEDS),
                      "stable_validation_tolerance": STABILITY_LIMIT, "p_before": P0.tolist(),
                      "p_after": P1.tolist(), "intercepts": [-1, 1], "phi": 0.4, "sigma": 0.75,
                      "updates": [asdict(rule) for rule in rules]},
        "gdp": gdp_fit, "horizons": HORIZONS, "bootstrap": {"replicates": 4000, "gdp_block": 8},
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "statsmodels")},
    }
    (RESULTS / "protocol.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Saved scores, bootstrap intervals and protocol", flush=True)


if __name__ == "__main__":
    main()
