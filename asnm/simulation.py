"""Shared MS-AR synthetic scenario generation, scoring, and paired bootstrap helpers."""
import numpy as np
import pandas as pd

from .msar import Update, filtered_paths, forecast_scores


TRAIN = 300
BREAK = 400
LENGTH = 470
POST = 40
P0 = np.array([[0.95, 0.05], [0.05, 0.95]])
P1 = np.array([[0.75, 0.25], [0.25, 0.75]])
FIXED = Update("fixed")
AR = Update("ar")
DECAYS = (0.80, 0.90, 0.95, 0.97, 0.99)
WINDOWS = (8, 16, 32, 64)
PRIORS = (2, 10, 30, 60)
HORIZONS = (1, 4)
STABILITY_LIMIT = 1.02


def simulate_scenarios(seed: int, include_variance: bool = False):
    """Simulate paired stable, switching-rate shift, and variance-shock MS-AR series."""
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
            path[BREAK + burn :] = P1
        elif scenario == "variance":
            noise[BREAK + burn : BREAK + burn + POST] *= 2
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


def baseline_rules(discount: Update, window: Update):
    return [AR, FIXED, Update("cumulative", discount.prior_strength), window, discount]


def rolling_origins(fit_end: int, target_stop: int, horizon: int) -> np.ndarray:
    """Start after selection is complete and keep targets within the split."""
    return np.arange(fit_end - 1, target_stop - horizon)


def score_update(y, train_end, model, update, origins, horizon, intervals: bool = False):
    alpha, transition = filtered_paths(y[: origins[-1] + 1], train_end, model, update)
    positions = origins - (train_end - 1)
    scores = forecast_scores(
        y,
        origins,
        alpha[positions],
        transition[positions],
        model,
        horizon,
        intervals=intervals,
    )
    return scores, transition[positions]


def summarize_scores(scores: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (
        scores.groupby(keys, sort=False)
        .agg(
            crps=("crps", "mean"),
            mae=("absolute_error", "mean"),
            coverage90=("covered90", "mean"),
            observations=("crps", "size"),
        )
        .reset_index()
    )


def bootstrap_differences(
    scores: pd.DataFrame,
    group: list[str],
    index: str,
    baseline: str = "fixed",
    block: int = 1,
) -> pd.DataFrame:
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
            rows.append(
                dict(
                    zip(group, labels if isinstance(labels, tuple) else (labels,)),
                    model=model,
                    reference=baseline,
                    mean_delta=errors.mean(),
                    ci_lower=lower,
                    ci_upper=upper,
                    paired_units=n,
                    relative_delta=errors.mean() / paired[baseline].mean(),
                )
            )
    return pd.DataFrame(rows)
