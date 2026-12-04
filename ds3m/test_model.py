import unittest

import torch

from .model import DS3M


class StructuredInferenceTests(unittest.TestCase):
    def test_elbo_backpropagates_into_transition_and_regime_posterior(self):
        torch.manual_seed(11)
        model = DS3M()
        context = torch.randn(4, 7, 1)
        model.loss(context).backward()
        for gradient in (model.logits.grad, model.discrete_posterior[-1].weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().max().item(), 0)
        forecast, regime = model.forecast(context, draws=16)
        self.assertEqual(forecast.shape, (4, 16))
        torch.testing.assert_close(regime.sum(-1), torch.ones(4))
