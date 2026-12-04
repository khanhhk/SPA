import unittest

import torch

from .model import DSARF


class RollingTests(unittest.TestCase):
    def test_per_origin_forecast_precedes_observation_update(self):
        torch.manual_seed(4)
        train = torch.randn(2, 8, 3)
        model = DSARF(train, factors=2, regimes=3)
        actual = torch.randn(5, 3)
        changed = actual.clone()
        changed[2:] += 20
        forecasts = model.rolling(train[-1], actual)
        alternative = model.rolling(train[-1], changed)
        torch.testing.assert_close(forecasts[:3], alternative[:3])
        self.assertFalse(torch.allclose(forecasts[3:], alternative[3:]))
