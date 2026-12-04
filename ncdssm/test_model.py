import unittest

import torch
from torch.nn import functional as F

from .model import NCDSSMLL


class FilterTests(unittest.TestCase):
    def test_rk4_matches_linear_mean_and_variance(self):
        model = NCDSSMLL(state_dim=2)
        with torch.no_grad():
            model.matrices.copy_(-0.2 * torch.eye(2))
        mean, covariance, _ = model.propagate(torch.ones(1, 2), torch.eye(2)[None], 0.7)
        expected_mean = torch.exp(torch.tensor(-0.2 * 0.7))
        discount = expected_mean.square()
        expected_variance = discount + F.softplus(model.diffusion_raw).square() * (1 - discount) / 0.4
        torch.testing.assert_close(mean[0], expected_mean.expand(2))
        torch.testing.assert_close(covariance[0], torch.diag(expected_variance))

    def test_missing_value_cannot_influence_filter(self):
        model = NCDSSMLL()
        mask = torch.tensor([[True, False, True]])
        values = torch.tensor([[0.3, -20.0, 0.2]])
        altered = torch.tensor([[0.3, 1000.0, 0.2]])
        first = model.filter(values, mask, [0.0, 0.1, 0.4], sample_auxiliary=False)[:3]
        second = model.filter(altered, mask, [0.0, 0.1, 0.4], sample_auxiliary=False)[:3]
        for left, right in zip(first, second):
            torch.testing.assert_close(left, right)
