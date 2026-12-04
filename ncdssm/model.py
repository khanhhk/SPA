"""Locally linear neural continuous-discrete state-space model."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class NCDSSMLL(nn.Module):
    def __init__(self, state_dim=6, bases=5, step=0.05):
        super().__init__()
        self.step = step
        self.mixing = nn.Sequential(nn.Linear(state_dim, 64), nn.Softplus(), nn.Linear(64, bases))
        matrix = -0.12 * torch.eye(state_dim).expand(bases, -1, -1).clone()
        matrix[:, 0, 1] = 0.6
        matrix[:, 1, 0] = torch.linspace(-0.35, -0.04, bases)
        self.matrices = nn.Parameter(matrix + 0.025 * torch.randn_like(matrix))
        self.diffusion_raw = nn.Parameter(torch.full((state_dim,), -3.7))
        self.measurement = nn.Parameter(torch.eye(state_dim)[0])
        self.initial_mean = nn.Parameter(torch.zeros(state_dim))
        self.initial_raw = nn.Parameter(torch.full((state_dim,), -0.6))
        self.auxiliary_raw = nn.Parameter(torch.tensor(-3.2))
        self.measurement_raw = nn.Parameter(torch.tensor(-3.0))
        self.emission_raw = nn.Parameter(torch.tensor(-3.0))

    def dynamics(self, mean):
        weights = self.mixing(mean).softmax(-1)
        return (weights @ self.matrices.flatten(1)).reshape(*mean.shape, mean.shape[-1])

    def propagate(self, mean, covariance, duration, transition=None):
        """Integrate the LL first and second moments with RK4."""
        steps = max(1, math.ceil(duration / self.step - 1e-9))
        dt = duration / steps
        diffusion = torch.diag(F.softplus(self.diffusion_raw).square())

        def slope(m, p, jacobian):
            drift = self.dynamics(m)
            first = (drift @ m.unsqueeze(-1)).squeeze(-1)
            second = drift @ p
            third = drift @ jacobian if jacobian is not None else None
            return first, second + second.transpose(-2, -1) + diffusion, third

        for _ in range(steps):
            start = (mean, covariance, transition)
            a = slope(*start)
            b = slope(*(x + dt * k / 2 if x is not None else None for x, k in zip(start, a)))
            c = slope(*(x + dt * k / 2 if x is not None else None for x, k in zip(start, b)))
            d = slope(*(x + dt * k if x is not None else None for x, k in zip(start, c)))
            mean, covariance, transition = (
                x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4) if x is not None else None
                for x, k1, k2, k3, k4 in zip(start, a, b, c, d)
            )
        return mean, covariance, transition

    def filter(self, observations, mask, timestamps, *, sample_auxiliary, smoother=False):
        mean = self.initial_mean.expand(len(observations), -1)
        base_cov = torch.diag(F.softplus(self.initial_raw).square())
        covariance = base_cov.expand(len(observations), -1, -1)
        identity = torch.eye(mean.shape[-1], device=mean.device, dtype=mean.dtype)
        q_scale, emission_scale = F.softplus(self.auxiliary_raw), F.softplus(self.emission_raw)
        measurement_variance = F.softplus(self.measurement_raw).square()
        auxiliary = observations + q_scale * torch.randn_like(observations) if sample_auxiliary else observations
        saved, likelihood = [], torch.zeros_like(observations[:, 0])
        for t, (y, a, present) in enumerate(zip(observations.unbind(1), auxiliary.unbind(1), mask.unbind(1))):
            transition = identity.expand_as(covariance) if smoother else None
            if t:
                mean, covariance, transition = self.propagate(
                    mean, covariance, timestamps[t] - timestamps[t - 1], transition
                )
            prediction, prior = mean, covariance
            if present.any():
                projected = covariance @ self.measurement
                variance = projected @ self.measurement + measurement_variance
                residual = a - mean @ self.measurement
                gain = projected / variance[:, None]
                estimate = mean + gain * residual[:, None]
                # Joseph form corresponds to the same Gaussian update as the square-root filter.
                transform = identity - gain.unsqueeze(-1) * self.measurement
                updated = (transform @ covariance @ transform.transpose(-2, -1)
                           + measurement_variance * gain.unsqueeze(-1) * gain.unsqueeze(-2))
                mean = torch.where(present[:, None], estimate, mean)
                covariance = torch.where(present[:, None, None], updated, covariance)
                log_a = -0.5 * (residual.square() / variance + variance.log() + math.log(2 * math.pi))
                log_y = (-0.5 * ((y - a) / emission_scale).square() - emission_scale.log()
                         - 0.5 * math.log(2 * math.pi))
                entropy = q_scale.log() + 0.5 * math.log(2 * math.pi * math.e)
                likelihood = likelihood + torch.where(present, log_a + log_y + entropy, 0)
            if smoother:
                saved.append((mean, covariance, prediction, prior, transition))
        return mean, covariance, likelihood, saved

    def loss(self, batch):
        timestamps = [t / 10 for t in range(batch.shape[1])]
        observation, mask = batch[..., 0], batch[..., 1].bool()
        _, _, log_evidence, _ = self.filter(observation, mask, timestamps, sample_auxiliary=True)
        return -log_evidence.sum() / mask.sum().clamp_min(1)

    def smooth(self, saved):
        estimate, covariance = saved[-1][:2]
        values = [estimate @ self.measurement]
        for t in range(len(saved) - 2, -1, -1):
            posterior_mean, posterior_cov = saved[t][:2]
            _, _, prior_mean, prior_cov, transition = saved[t + 1]
            gain = torch.linalg.solve(prior_cov, transition @ posterior_cov).transpose(-2, -1)
            estimate = posterior_mean + (gain @ (estimate - prior_mean).unsqueeze(-1)).squeeze(-1)
            covariance = posterior_cov + gain @ (covariance - prior_cov) @ gain.transpose(-2, -1)
            values.append(estimate @ self.measurement)
        return torch.stack(values[::-1], dim=1)

    @torch.inference_mode()
    def forecast(self, mean, covariance, length, draws):
        # Draw at each target from the propagated marginal. These draws estimate
        # pointwise MSE and are not used as coherent joint trajectories.
        average, scale = [], []
        noise_var = F.softplus(self.emission_raw).square() + F.softplus(self.measurement_raw).square()
        for _ in range(length):
            mean, covariance, _ = self.propagate(mean, covariance, 0.1)
            average.append(mean @ self.measurement)
            scale.append((self.measurement @ covariance @ self.measurement + noise_var).clamp_min(1e-8).sqrt())
        predicted, sigma = torch.stack(average, 1), torch.stack(scale, 1)
        return predicted[:, None] + sigma[:, None] * torch.randn(len(predicted), draws, length)
