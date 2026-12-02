"""Causal inference and exact short-horizon forecasts for Gaussian MS-AR(1)."""
from collections import deque
from dataclasses import dataclass
from itertools import product
import warnings

import numpy as np
from scipy.special import logsumexp, ndtr
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression


@dataclass(frozen=True)
class Model:
    intercept: np.ndarray
    phi: float
    sigma: float
    transition: np.ndarray
    filtered: np.ndarray
    train_loglik: float | None = None


@dataclass(frozen=True)
class Update:
    name: str
    prior_strength: float = 0
    decay: float = 1
    window: int = 0


def fit_models(y):
    x = np.column_stack((np.ones(len(y) - 1), y[:-1]))
    intercept, phi = np.linalg.lstsq(x, y[1:], rcond=None)[0]
    residuals = y[1:] - x @ [intercept, phi]
    sigma = float(np.sqrt(np.mean(residuals**2)))
    ar = Model(np.array([intercept]), float(phi), sigma, np.ones((1, 1)), np.ones(1))

    model = MarkovRegression(y[1:], k_regimes=2, exog=y[:-1, None], switching_exog=False)
    fits = []
    offsets = np.quantile(residuals, [[0.30, 0.70], [0.10, 0.60]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.filterwarnings("ignore", message="Invalid regime transition probabilities.*")
        for stay in (0.60, 0.85, 0.95):
            for low, high in offsets:
                start = np.array([stay, 1 - stay, intercept + low, intercept + high, phi, sigma**2])
                with np.errstate(invalid="ignore", divide="ignore"):
                    fit = model.fit(start_params=start, em_iter=8, maxiter=200, disp=False)
                if np.isfinite(fit.llf) and np.isfinite(fit.params).all():
                    fits.append(fit)
    converged = [result for result in fits if result.mle_retvals["converged"]]
    if not converged:
        raise RuntimeError("No deterministic start converged for MS-AR(1)")
    best = max(converged, key=lambda result: result.llf)
    order = np.argsort(best.params[2:4])
    # Statsmodels stores destination in rows. The experiment stores source in rows.
    transition = best.regime_transition[:, :, 0].T[np.ix_(order, order)]
    switching = Model(best.params[2:4][order], float(best.params[4]),
                      float(np.sqrt(best.params[5])), transition,
                      best.filtered_marginal_probabilities[-1, order], float(best.llf))
    return ar, switching


def transition_posterior(alpha, transition, log_emission):
    with np.errstate(divide="ignore"):
        log_joint = np.log(alpha[:, None] * transition) + log_emission
    return np.exp(log_joint - logsumexp(log_joint))


def filtered_paths(y, train_end, model, update):
    """Return forecasts' states, beginning at the last training observation."""
    transition = model.transition
    alpha = model.filtered
    count = np.zeros_like(transition)
    recent = deque()
    prior = update.prior_strength * transition
    alphas, transitions = [alpha], [transition]
    for j in range(train_end, len(y)):
        delta = (y[j] - model.intercept - model.phi * y[j - 1]) / model.sigma
        pair = transition_posterior(alpha, transition, -0.5 * delta**2)
        alpha = pair.sum(axis=0)

        if update.prior_strength:
            if update.window:
                if len(recent) == update.window:
                    count -= recent.popleft()
                recent.append(pair)
                count += pair
            else:
                count = update.decay * count + pair
            counts = count + prior
            transition = counts / counts.sum(axis=1, keepdims=True)
        alphas.append(alpha)
        transitions.append(transition)
    return np.stack(alphas), np.stack(transitions)


def oracle_paths(y, train_end, model, schedule):
    """Filter with the simulated transition law and fitted observation parameters."""
    transition = schedule[0]
    stationary = np.array([transition[1, 0], transition[0, 1]])
    alpha = stationary / stationary.sum()
    alphas = []
    for j in range(1, len(y)):
        delta = (y[j] - model.intercept - model.phi * y[j - 1]) / model.sigma
        alpha = transition_posterior(alpha, schedule[j], -0.5 * delta**2).sum(axis=0)
        if j >= train_end - 1:
            alphas.append(alpha)
    return np.stack(alphas)


def gaussian_absolute_moment(delta, sigma):
    standardized = delta / sigma
    density = np.exp(-0.5 * standardized**2) / np.sqrt(2 * np.pi)
    return 2 * sigma * density + delta * (2 * ndtr(standardized) - 1)


def mixture_quantile(level, weights, means, sigma):
    low = means.min(axis=1) - 9 * sigma
    high = means.max(axis=1) + 9 * sigma
    for _ in range(36):
        midpoint = (low + high) / 2
        cdf = (weights * ndtr((midpoint[:, None] - means) / sigma)).sum(axis=1)
        low = np.where(cdf < level, midpoint, low)
        high = np.where(cdf >= level, midpoint, high)
    return (low + high) / 2


def forecast_scores(y, origins, alpha, transition, model, horizon, *,
                    oracle_schedule=None, intervals=False):
    """Integrate all regime paths to score the forecast without Monte Carlo."""
    regimes = len(model.intercept)
    paths = np.array(list(product(range(regimes), repeat=horizon)))
    step_transitions = [transition] * horizon if oracle_schedule is None else [
        oracle_schedule[origins + step] for step in range(1, horizon + 1)
    ]
    next_state = np.einsum("ti,tij->tj", alpha, step_transitions[0])
    weights = next_state[:, paths[:, 0]].copy()
    for step in range(1, horizon):
        weights *= step_transitions[step][:, paths[:, step - 1], paths[:, step]]
    weights /= weights.sum(axis=1, keepdims=True)

    powers = model.phi ** np.arange(horizon)
    offsets = model.intercept[paths] @ powers[::-1]
    means = (model.phi**horizon * y[origins])[:, None] + offsets
    sigma = model.sigma * np.sqrt(powers @ powers)
    actual = y[origins + horizon]
    difference = actual[:, None] - means
    internal_distances = gaussian_absolute_moment(offsets[:, None] - offsets, np.sqrt(2) * sigma)
    crps = (
        (weights * gaussian_absolute_moment(difference, sigma)).sum(axis=1)
        - 0.5 * np.einsum("ij,jk,ik->i", weights, internal_distances, weights)
    )
    mean = (weights * means).sum(axis=1)
    pit = (weights * ndtr(difference / sigma)).sum(axis=1)
    scores = {
        "actual": actual, "mean": mean, "crps": crps,
        "absolute_error": np.abs(actual - mean), "pit": pit,
        "covered90": (pit >= 0.05) & (pit <= 0.95),
    }
    if intervals:
        scores["low90"] = mixture_quantile(0.05, weights, means, sigma)
        scores["high90"] = mixture_quantile(0.95, weights, means, sigma)
    return scores
