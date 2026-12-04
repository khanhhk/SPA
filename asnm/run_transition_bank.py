"""Calibrate and independently evaluate Adaptive Switching and Noise Mixture (ASNM)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .msar import Update, fit_models, forecast_scores, oracle_paths
from .run_experiment import (BREAK, FIXED, HORIZONS, LENGTH, POST, STABILITY_LIMIT, TRAIN,
                            baseline_rules, bootstrap_differences, score_update, simulate_scenarios)
from .transition_bank import SPEED_FACTORS, SPEED_PRIOR, Bank, bank_crps, filter_bank


VALIDATION_SEEDS = range(41000, 41064)
TEST_SEEDS = range(42000, 42400)
ORIGINS = np.arange(BREAK, BREAK + POST)
POSITIONS = ORIGINS - (TRAIN - 1)
GRID = [Bank(speed, scale) for speed in (0.02, 0.05, 0.10, 0.20) for scale in (0.04, 0.10)]
DISCOUNT = Update("discount", prior_strength=10, decay=0.95)
WINDOW = Update("window", prior_strength=10, window=32)


def bank_scores(y, model, config, horizons):
    posterior, transitions, sigmas = filter_bank(y[:ORIGINS[-1] + 1], TRAIN, model, config)
    return [bank_crps(y, ORIGINS, posterior[POSITIONS], transitions, sigmas, model, h).mean()
            for h in horizons]


def validation_scores(seed):
    scenarios = simulate_scenarios(seed)
    _, model = fit_models(scenarios["stable"][0][:TRAIN])
    return [[score_update(y, TRAIN, model, FIXED, ORIGINS, 4)[0]["crps"].mean(),
             *[bank_scores(y, model, config, (4,))[0] for config in GRID]]
            for y, _ in scenarios.values()]


def validate(pool, output):
    averages = np.array(list(pool.map(validation_scores, VALIDATION_SEEDS))).mean(axis=0)
    relative = averages[:, 1:] / averages[:, :1]
    eligible = np.flatnonzero(relative[0] <= STABILITY_LIMIT)
    if not len(eligible):
        raise RuntimeError("No candidate met the preregistered stable-scenario tolerance.")
    selected = min(eligible, key=lambda i: (relative[1, i], relative[0, i]))
    pd.DataFrame([
        {**asdict(config), "stable_crps": averages[0, i + 1], "shift_crps": averages[1, i + 1],
         "stable_relative_crps": relative[0, i], "shift_relative_crps": relative[1, i],
         "selected": i == selected}
        for i, config in enumerate(GRID)
    ]).to_csv(output / "transition_bank_validation.csv", index=False, float_format="%.10g")
    return GRID[selected]


def test_scores(seed, config):
    scenarios = simulate_scenarios(seed, include_variance=True)
    ar, model = fit_models(scenarios["stable"][0][:TRAIN])
    rows = []
    for scenario, (y, schedule) in scenarios.items():
        by_model = {
            rule.name: [score_update(y, TRAIN, ar if rule.name == "ar" else model, rule, ORIGINS, h)
                        [0]["crps"].mean() for h in HORIZONS]
            for rule in baseline_rules(DISCOUNT, WINDOW)
        }
        for name, bank in (("bank", config), ("speed_only", Bank(config.speed_reset, 0)),
                           ("scale_only", Bank(0, config.scale_reset))):
            by_model[name] = bank_scores(y, model, bank, HORIZONS)
        alpha = oracle_paths(y[:ORIGINS[-1] + 1], TRAIN, model, schedule)[POSITIONS]
        by_model["oracle"] = [forecast_scores(y, ORIGINS, alpha, schedule[ORIGINS], model, h,
                                              oracle_schedule=schedule)["crps"].mean() for h in HORIZONS]
        rows.extend({"seed": seed, "scenario": scenario, "model": name, "horizon": h, "crps": score}
                    for name, values in by_model.items() for h, score in zip(HORIZONS, values))
    return rows


def test(pool, output, config):
    rows = []
    for i, batch in enumerate(pool.map(partial(test_scores, config=config), TEST_SEEDS), start=1):
        rows.extend(batch)
        if i % 50 == 0:
            print(f"Independent test: {i}/{len(TEST_SEEDS)} series", flush=True)
    scores = pd.DataFrame(rows)
    conditions = ["scenario", "horizon"]
    summary = scores.groupby([*conditions, "model"], sort=False).crps.agg(["mean", "size"])
    summary.rename(columns={"mean": "crps", "size": "series"}).to_csv(
        output / "transition_bank_summary.csv", float_format="%.10g")
    comparisons = pd.concat([
        bootstrap_differences(scores, conditions, "seed", baseline=reference).query("model == 'bank'")
        for reference in ("fixed", "discount", "cumulative", "window", "ar", "speed_only", "scale_only")
    ], ignore_index=True)
    comparisons.to_csv(output / "transition_bank_ci.csv", index=False, float_format="%.10g")
    scores.to_csv(output / "transition_bank_scores.csv.gz", index=False, float_format="%.10g",
                  compression={"method": "gzip", "mtime": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("validation", "test", "all"), default="all")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "independent")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build = args.output / "transition_bank_protocol.json"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage != "test":
            print(f"Selecting candidates on {len(VALIDATION_SEEDS)} independent validation series", flush=True)
            config = validate(pool, args.output)
            protocol = {
                "selected": asdict(config), "validation_seeds": list(VALIDATION_SEEDS),
                "test_seeds": list(TEST_SEEDS), "training_observations": TRAIN,
                "series_length": LENGTH, "evaluation_start": BREAK, "origins": POST,
                "primary": {"scenario": "shift", "horizon": 4, "reference": "fixed"},
                "stable_validation_limit": STABILITY_LIMIT, "paired_bootstrap_replicates": 4000,
                "speed_factors": SPEED_FACTORS, "speed_prior": SPEED_PRIOR,
                "scale_factors": (1.0, 2.0), "scale_prior": (0.95, 0.05),
                "baselines": [asdict(rule) for rule in baseline_rules(DISCOUNT, WINDOW)],
                "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "statsmodels")},
            }
            build.write_text(json.dumps(protocol, indent=2) + "\n")
            print(f"Frozen configuration: {config}", flush=True)
        if args.stage != "validation":
            config = Bank(**json.loads(build.read_text())["selected"])
            test(pool, args.output, config)


if __name__ == "__main__":
    main()
