"""RED-SDS with recurrent state-to-switch feedback and explicit durations."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .utils import Gaussian


def log_normal(x, mean, scale):
    return (-0.5 * ((x - mean) / scale).square() - scale.log() - 0.5 * math.log(2 * math.pi)).sum(-1)


def duration_log_probabilities(logits):
    """Get continuation and reset probabilities from a duration PMF."""
    log_mass = logits.log_softmax(-1)
    log_tail = log_mass.flip((-1,)).logcumsumexp(-1).flip((-1,))
    impossible = torch.full_like(log_mass[..., :1], -1e30)
    next_tail = torch.cat((log_tail[..., 1:], impossible), dim=-1)
    return next_tail - log_tail, log_mass - log_tail


def forward_messages(initial, evidence, transitions, stay, reset):
    """Log joint weights over (regime, age); age index zero is a fresh segment."""
    alpha = torch.cat((initial.unsqueeze(-1), initial.new_full((*initial.shape, stay.shape[-1] - 1), -1e30)),
                      dim=-1) + evidence[:, 0, :, None]
    messages = [alpha]
    for t in range(1, evidence.shape[1]):
        ending = (alpha + reset[:, t]).logsumexp(-1)
        fresh = (ending.unsqueeze(-1) + transitions[:, t]).logsumexp(-2)
        aged = alpha[..., :-1] + stay[:, t, :, :-1]
        alpha = torch.cat((fresh.unsqueeze(-1), aged), dim=-1) + evidence[:, t, :, None]
        messages.append(alpha)
    return torch.stack(messages, dim=1)


def smoothed_probabilities(messages, evidence, transitions, stay, reset):
    """Backward recursion over the same reset and continuation branches."""
    beta = torch.zeros_like(messages[:, -1])
    smoothed = [messages[:, -1]]
    for t in range(evidence.shape[1] - 1, 0, -1):
        future = beta + evidence[:, t, :, None]
        renewed = (transitions[:, t] + future[..., 0].unsqueeze(-2)).logsumexp(-1)
        continuing = F.pad(future[..., 1:], (0, 1), value=-1e30)
        beta = torch.logaddexp(reset[:, t] + renewed.unsqueeze(-1), stay[:, t] + continuing)
        smoothed.append(messages[:, t - 1] + beta)
    weights = torch.stack(smoothed[::-1], dim=1)
    return weights.flatten(-2).softmax(-1).reshape_as(weights)


class REDSDS(nn.Module):
    def __init__(self, regimes=2, latent=2, max_duration=20):
        super().__init__()
        self.regimes, self.latent, self.max_duration = regimes, latent, max_duration
        self.series = nn.Embedding(8, 5)
        self.control = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 16))
        self.duration = nn.Sequential(nn.Linear(16, 64), nn.ReLU(),
                                      nn.Linear(64, regimes * max_duration))
        self.switch = nn.Sequential(nn.Linear(latent + 16, 4 * regimes**2), nn.ReLU(),
                                    nn.Linear(4 * regimes**2, regimes**2))
        self.initial = nn.Parameter(torch.zeros(regimes))
        self.initial_state = nn.Parameter(torch.zeros(regimes, latent))
        self.dynamics = nn.ModuleList(Gaussian(latent + 16, latent, 32) for _ in range(regimes))
        self.emission = nn.Sequential(nn.Linear(latent, 8), nn.ReLU(), Gaussian(8, 1, 32))
        self.embed = nn.GRU(1, 4, batch_first=True, bidirectional=True)
        self.inference = nn.RNNCell(latent + 8 + 16, 16)
        self.posterior = Gaussian(16, latent, 32)
        self.temperature = 1.0

    def controls(self, calendar, ids):
        embedding = self.series(ids)[:, None].expand(-1, calendar.shape[1], -1)
        return self.control(torch.cat((calendar, embedding), dim=-1))

    def regime_parameters(self, z_previous, u):
        switch = self.switch(torch.cat((z_previous, u), dim=-1))
        switch = switch.unflatten(-1, (self.regimes, self.regimes)) / self.temperature
        duration = self.duration(u).unflatten(-1, (self.regimes, self.max_duration)) / self.temperature
        return switch.log_softmax(-1), *duration_log_probabilities(duration)

    def dynamics_parameters(self, z_previous, u):
        inputs = torch.cat((z_previous, u), dim=-1)
        mean, sigma = zip(*(net(inputs) for net in self.dynamics))
        return z_previous.unsqueeze(-2) + torch.stack(mean, -2), torch.stack(sigma, -2)

    def infer(self, y, u):
        embedding, _ = self.embed(y)
        hidden = y.new_zeros(len(y), 16)
        z = y.new_zeros(len(y), self.latent)
        path, log_q = [], []
        for encoded, control in zip(embedding.unbind(1), u.unbind(1)):
            hidden = self.inference(torch.cat((z, encoded, control), -1), hidden)
            mean, scale = self.posterior(hidden)
            z = mean + scale * torch.randn_like(mean)
            path.append(z)
            log_q.append(log_normal(z, mean, scale))
        return torch.stack(path, dim=1), torch.stack(log_q, dim=1)

    def latent_messages(self, z, u):
        previous = F.pad(z[:, :-1], (0, 0, 1, 0))
        prior_mean, prior_scale = self.dynamics_parameters(previous, u)
        first = log_normal(z[:, :1, None], self.initial_state, torch.ones_like(self.initial_state))
        later = log_normal(z[:, 1:, None], prior_mean[:, 1:], prior_scale[:, 1:])
        evidence = torch.cat((first, later), dim=1)
        switch, stay, reset = self.regime_parameters(previous, u)
        initial = self.initial.log_softmax(-1).expand(len(z), -1)
        return forward_messages(initial, evidence, switch, stay, reset)

    def loss(self, batch):
        y, calendar, ids = batch[..., :1], batch[..., 1:5], batch[:, 0, 5].long()
        u = self.controls(calendar, ids)
        z, log_q = self.infer(y, u)
        messages = self.latent_messages(z, u)
        log_p_z = messages[:, -1].flatten(1).logsumexp(-1)
        log_p_y = log_normal(y, *self.emission(z)).sum(-1)
        return -(log_p_y + log_p_z - log_q.sum(-1)).mean() / y.shape[1]

    @torch.inference_mode()
    def forecast(self, y, calendar, ids, samples):
        contexts, length = y.shape[:2]
        def expand(x):
            return x.repeat_interleave(samples, dim=0)
        y, u = expand(y), self.controls(expand(calendar), expand(ids))
        z, _ = self.infer(y, u[:, :length])
        messages = self.latent_messages(z, u[:, :length])
        final = torch.multinomial(messages[:, -1].flatten(1).softmax(-1), 1).squeeze(-1)
        regime, age = final // self.max_duration, final % self.max_duration
        z = z[:, -1]
        index = torch.arange(len(z), device=z.device)
        future = []
        for step in u[:, length:].unbind(1):
            switch, stay, _ = self.regime_parameters(z, step)
            continue_segment = torch.rand_like(z[:, 0]) < stay[index, regime, age].exp()
            candidate = torch.multinomial(switch[index, regime].exp(), 1).squeeze(1)
            regime = torch.where(continue_segment, regime, candidate)
            age = torch.where(continue_segment, age + 1, 0)
            mean, scale = self.dynamics_parameters(z, step)
            z = mean[index, regime] + scale[index, regime] * torch.randn_like(z)
            predicted, sigma = self.emission(z)
            future.append(predicted + sigma * torch.randn_like(predicted))
        return torch.cat(future, dim=-1).reshape(contexts, samples, -1)
