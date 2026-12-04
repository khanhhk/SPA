"""Non-amortized variational factorization and switching VAR dynamics (DSARF)."""
import torch
from torch import nn
from torch.nn import functional as F

from _experiment import Gaussian, normal_kl


class SwitchingVAR(nn.Module):
    def __init__(self, factors):
        super().__init__()
        self.linear = nn.Linear(2 * factors, factors)
        self.deep = Gaussian(2 * factors, factors, 32)
        self.gate = nn.Sequential(nn.Linear(2 * factors, 32), nn.Tanh(),
                                  nn.Linear(32, factors), nn.Sigmoid())

    def forward(self, previous):
        mean, scale = self.deep(previous)
        gate = self.gate(previous)
        return torch.lerp(self.linear(previous), mean, gate), scale


class DSARF(nn.Module):
    def __init__(self, train, factors, regimes):
        super().__init__()
        self.regimes = regimes
        _, _, basis = torch.linalg.svd(train.nan_to_num().flatten(0, 1), full_matrices=False)
        basis = basis[:factors]
        weights = train.nan_to_num() @ basis.T
        self.factor_mean = nn.Parameter(basis.clone())
        self.factor_logscale = nn.Parameter(torch.full_like(basis, -3.5))
        self.weight_mean = nn.Parameter(weights.clone())
        self.weight_logscale = nn.Parameter(torch.full_like(weights, -2.5))
        self.global_mean = nn.Parameter(torch.zeros(factors))
        self.global_logscale = nn.Parameter(torch.zeros(factors))
        self.factor_prior = Gaussian(factors, basis.numel(), 32)
        self.switch = nn.Linear(regimes, regimes)
        self.dynamics = nn.ModuleList(SwitchingVAR(factors) for _ in range(regimes))
        self.observation_scale = 0.2

    def parameters_by_regime(self, lags):
        mean, scale = zip(*(net(lags) for net in self.dynamics))
        return torch.stack(mean, dim=-2), torch.stack(scale, dim=-2)

    def loss(self, days, index):
        mean = self.weight_mean[index]
        scale = self.weight_logscale[index].exp()
        latent = mean + scale * torch.randn_like(mean)
        factor_scale = self.factor_logscale.exp()
        factors = self.factor_mean + factor_scale * torch.randn_like(factor_scale)
        global_scale = self.global_logscale.exp()
        embedding = self.global_mean + global_scale * torch.randn_like(global_scale)
        factor_mean, factor_prior_scale = self.factor_prior(embedding)
        kl_factors = normal_kl(self.factor_mean.flatten(), factor_scale.flatten(),
                              factor_mean, factor_prior_scale).sum()
        kl_global = normal_kl(self.global_mean, global_scale,
                              torch.zeros_like(embedding), torch.ones_like(embedding)).sum()
        residual = (days.nan_to_num() - latent @ factors) / self.observation_scale
        reconstruction = (0.5 * residual.square() * days.isfinite()).sum()
        inputs = torch.cat((latent[:, 1:-1], latent[:, :-2]), dim=-1)
        prior_mean, prior_scale = self.parameters_by_regime(inputs)
        w = latent[:, 2:, None]
        evidence = (-0.5 * ((w - prior_mean) / prior_scale).square() - prior_scale.log()).sum(-1)
        kl_weights = normal_kl(mean[:, 2:, None], scale[:, 2:, None], prior_mean, prior_scale).sum(-1)
        q = latent.new_full((len(days), self.regimes), 1 / self.regimes)
        kl = normal_kl(mean[:, :2], scale[:, :2], torch.zeros_like(mean[:, :2]),
                       torch.ones_like(scale[:, :2])).sum()
        for t in range(inputs.shape[1]):
            log_prior = self.switch(q).log_softmax(-1)
            log_q = (log_prior + evidence[:, t]).log_softmax(-1)
            q = log_q.exp()
            kl = kl + (q * (kl_weights[:, t] + log_q - log_prior)).sum()
        global_cost = (kl_factors + kl_global) * len(days) / len(self.weight_mean)
        return (reconstruction + kl + global_cost) / days.numel()

    @torch.inference_mode()
    def rolling(self, context, observations):
        # Exact conditional factor weights within each Gaussian regime, with posterior
        # mixture compressed to its mean for the next VAR lag.
        factors = self.factor_mean
        last = [factors.new_zeros(factors.shape[0])] * 2
        q = factors.new_full((self.regimes,), 1 / self.regimes)
        predictions = []
        for observed in torch.cat((context, observations)):
            prior = self.switch(q).softmax(-1)
            mean, scale = self.parameters_by_regime(torch.cat(last))
            predictions.append((prior @ mean) @ factors)
            available = observed.isfinite()
            design = factors[:, available]
            value = observed[available]
            if value.numel():
                precision = scale.reciprocal().square()
                noise_var = self.observation_scale**2
                system = torch.diag_embed(precision) + (design @ design.T) / noise_var
                rhs = precision * mean + (design @ value) / noise_var
                updated = torch.linalg.solve(system, rhs.unsqueeze(-1)).squeeze(-1)
                residual = value - mean @ design
                quadratic = ((residual * (value - updated @ design)).sum(-1)) / noise_var
                logdet = 2 * scale.log().sum(-1) + torch.linalg.slogdet(system).logabsdet
                q = (prior.log() - 0.5 * (quadratic + logdet)).softmax(-1)
                last = [q @ updated, last[0]]
            else:
                q = prior
                last = [prior @ mean, last[0]]
        return torch.stack(predictions[len(context):])
