"""Causal model averaging over regime switching rates and observation scales."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .msar import gaussian_absolute_moment


SPEED_FACTORS = (1.0, 2.0, 4.0, 8.0)
SPEED_PRIOR = (0.9, 0.1 / 3, 0.1 / 3, 0.1 / 3)


@dataclass(frozen=True)
class Bank:
    speed_reset: float
    scale_reset: float


def reset_kernel(prior, probability):
    """Keep the current index or resample from a fixed prior."""
    return (1 - probability) * np.eye(len(prior)) + probability * np.array(prior)


def speed_matrices(base):
    """Scale the off-diagonals jointly, preserving the stationary law."""
    off_diagonal = np.array([base[0, 1], base[1, 0]])
    # For an already fast fitted chain, leave the unscaled candidate intact.
    ceiling = 1.0 / max(off_diagonal.max(), np.finfo(float).tiny)
    jumps = np.minimum(SPEED_FACTORS, ceiling)[:, None] * off_diagonal
    transition = np.empty((len(jumps), 2, 2))
    transition[:, 0, 0] = 1 - jumps[:, 0]
    transition[:, 0, 1] = jumps[:, 0]
    transition[:, 1, 0] = jumps[:, 1]
    transition[:, 1, 1] = 1 - jumps[:, 1]
    return transition


def filter_bank(y, train_end, model, config):
    """Filter a joint state indexed by switching speed, noise scale and regime."""
    transitions = speed_matrices(model.transition)
    scales, scale_prior = ((1.0, 2.0), (0.95, 0.05)) if config.scale_reset else ((1.0,), (1.0,))
    sigmas = model.sigma * np.array(scales)
    q_speed = reset_kernel(SPEED_PRIOR, config.speed_reset)
    q_scale = reset_kernel(scale_prior, config.scale_reset)
    posterior = np.zeros((len(transitions), len(sigmas), 2))
    posterior[0, 0] = model.filtered
    history = [posterior]
    for t in range(train_end, len(y)):
        predicted_modes = np.einsum("rvi,ra,vb->abi", posterior, q_speed, q_scale)
        predicted = np.einsum("abi,aij->abj", predicted_modes, transitions)
        residual = y[t] - model.phi * y[t - 1] - model.intercept
        log_likelihood = -0.5 * (residual / sigmas[:, None])**2 - np.log(sigmas[:, None])
        with np.errstate(divide="ignore"):
            log_joint = np.log(predicted) + log_likelihood
        posterior = np.exp(log_joint - log_joint.max())
        posterior /= posterior.sum()
        history.append(posterior)
    return np.stack(history), transitions, sigmas


def bank_crps(y, origins, posterior, transitions, sigmas, model, horizon):
    """Keep speed and scale constant within each forecast path and average over them."""
    paths = np.array(list(product(range(2), repeat=horizon)))
    destination = np.einsum("trvi,rij->trvj", posterior, transitions)
    path_weight = destination[..., paths[:, 0]].copy()
    for step in range(1, horizon):
        path_weight *= transitions[:, None, paths[:, step - 1], paths[:, step]]
    powers = model.phi ** np.arange(horizon)
    offsets = model.intercept[paths] @ powers[::-1]
    weights = path_weight.sum(axis=1).reshape(len(origins), -1)
    offsets = np.tile(offsets, len(sigmas))
    std = np.repeat(sigmas * np.sqrt(powers @ powers), len(paths))
    actual = y[origins + horizon] - model.phi**horizon * y[origins]
    distances = gaussian_absolute_moment(
        offsets[:, None] - offsets, np.hypot(std[:, None], std)
    )
    return (
        (weights * gaussian_absolute_moment(actual[:, None] - offsets, std)).sum(axis=1)
        - 0.5 * np.einsum("ij,jk,ik->i", weights, distances, weights)
    )
