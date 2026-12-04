"""Structured variational DS³M for autoregressive, univariate observations."""
import torch
from torch import nn
from torch.nn import functional as F

from _experiment import Gaussian, normal_kl


class DS3M(nn.Module):
    def __init__(self, hidden=10, latent=2, regimes=2):
        super().__init__()
        self.h_dim, self.z_dim, self.regimes = hidden, latent, regimes
        self.history = nn.GRU(1, hidden, batch_first=True)
        self.reverse = nn.GRU(hidden + 1, hidden, batch_first=True)
        self.logits = nn.Parameter(2.2 * torch.eye(regimes))
        self.initial_logits = nn.Parameter(torch.zeros(regimes))
        self.discrete_posterior = nn.Sequential(nn.Linear(hidden + regimes, 16), nn.Tanh(),
                                                nn.Linear(16, regimes))
        self.state_posterior = nn.ModuleList(Gaussian(hidden + latent, latent, 16) for _ in range(regimes))
        self.dynamics = nn.ModuleList(Gaussian(hidden + latent, latent, 16) for _ in range(regimes))
        self.emission = nn.ModuleList(Gaussian(hidden + latent, 1, 16) for _ in range(regimes))

    def transition_matrix(self):
        return self.logits.softmax(dim=-1)

    def advance(self, y, hidden):
        shape = y.shape[:-1]
        _, next_hidden = self.history(y.reshape(-1, 1, 1), hidden.reshape(1, -1, self.h_dim))
        return next_hidden.squeeze(0).reshape(*shape, self.h_dim)

    def transition_parameters(self, hidden, previous):
        features = torch.cat((hidden, previous), dim=-1)
        means, scales = zip(*(net(features) for net in self.dynamics))
        return torch.stack(means, dim=-2), torch.stack(scales, dim=-2)

    def emission_parameters(self, hidden, states):
        means, scales = zip(*(net(torch.cat((hidden, states[..., regime, :]), dim=-1))
                              for regime, net in enumerate(self.emission)))
        return torch.stack(means, dim=-2), torch.stack(scales, dim=-2)

    @staticmethod
    def choose(states, regime):
        index = regime[..., None, None].expand(*regime.shape, 1, states.shape[-1])
        return states.gather(-2, index).squeeze(-2)

    def posterior(self, y, objective=False):
        previous_y = torch.cat((torch.zeros_like(y[:, :1]), y[:, :-1]), dim=1)
        h, _ = self.history(previous_y)
        backward_input = torch.cat((y, h), dim=-1).flip((1,))
        backward = self.reverse(backward_input)[0].flip((1,))
        log_matrix = self.logits.log_softmax(dim=-1)
        z = y.new_zeros(len(y), self.z_dim)
        regime = torch.zeros(len(y), dtype=torch.long, device=y.device)
        loss = y.new_zeros(len(y))
        for t, (observed, ht, at) in enumerate(zip(y.unbind(1), h.unbind(1), backward.unbind(1))):
            indicator = F.one_hot(regime, self.regimes).to(y.dtype) if t else y.new_zeros(len(y), self.regimes)
            log_q = self.discrete_posterior(torch.cat((at, indicator), -1)).log_softmax(dim=-1)
            posterior_input = torch.cat((at, z), dim=-1)
            means, scales = zip(*(net(posterior_input) for net in self.state_posterior))
            mean, scale = torch.stack(means, -2), torch.stack(scales, -2)
            candidates = mean + scale * torch.randn_like(mean)
            q = log_q.exp()
            if objective:
                prior_mean, prior_scale = self.transition_parameters(ht, z)
                y_mean, y_scale = self.emission_parameters(ht, candidates)
                nll = (0.5 * ((observed[:, None] - y_mean) / y_scale).square() + y_scale.log()).sum(-1)
                continuous_kl = normal_kl(mean, scale, prior_mean, prior_scale).sum(-1)
                log_prior = log_matrix[regime] if t else self.initial_logits.log_softmax(dim=-1)
                loss = loss + (q * (nll + continuous_kl + log_q - log_prior)).sum(-1)
            regime = torch.multinomial(q, 1).squeeze(-1)
            z = self.choose(candidates, regime)
        return loss.mean() / y.shape[1], z, regime, h[:, -1]

    def loss(self, y):
        return self.posterior(y, objective=True)[0]

    def forecast(self, y, draws):
        batch = len(y)
        histories = y[:, None].expand(-1, draws, -1, -1).reshape(batch * draws, y.shape[1], 1)
        _, z, regime, hidden = self.posterior(histories)
        hidden = self.advance(histories[:, -1], hidden)
        probability = self.transition_matrix()[regime]
        next_regime = torch.multinomial(probability, 1).squeeze(-1)
        mean, scale = self.transition_parameters(hidden, z)
        latent = mean + scale * torch.randn_like(mean)
        y_mean, y_scale = self.emission_parameters(hidden, latent)
        samples = self.choose(y_mean + y_scale * torch.randn_like(y_mean), next_regime)
        return samples.reshape(batch, draws), probability.reshape(batch, draws, -1).mean(1)
