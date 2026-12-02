import unittest
from types import SimpleNamespace

import torch

from .run_ds3m_extension import State, assimilate, empirical_crps, increased_switching


class TransitionExperimentTests(unittest.TestCase):
    def test_switching_intervention_preserves_stationary_law(self):
        base = torch.tensor([[0.90, 0.10], [0.25, 0.75]])
        changed = increased_switching(base)
        pi = torch.tensor([0.25, 0.10]) / 0.35
        torch.testing.assert_close(changed.sum(dim=1), torch.ones(2))
        torch.testing.assert_close(pi @ changed, pi)
        torch.testing.assert_close(1 - changed.diag(), 1.6 * (1 - base.diag()))

    def test_empirical_crps_matches_definition(self):
        forecast = torch.tensor([[-1.0, 1.0, 2.0], [2.0, 2.0, 2.0]])
        actual = torch.tensor([0.0, 1.0])
        expected = (forecast - actual[:, None]).abs().mean(-1) - (
            0.5 * (forecast[:, :, None] - forecast[:, None, :]).abs().mean((-2, -1))
        )
        torch.testing.assert_close(empirical_crps(forecast, actual), expected)

    def test_uninformative_emission_leaves_transition_weights_at_prior(self):
        zero = lambda x: torch.zeros_like(x[..., :1])
        one = lambda x: torch.ones_like(x[..., :1])
        model = SimpleNamespace(
            d_dim=2, z_dim=1, h_dim=1, rnn_forward=lambda x, h: (x, h),
            ztrainsition_list=[torch.nn.Identity()] * 2,
            ztrainsition_mean_list=[zero] * 2, ztrainsition_std_list=[one] * 2,
            yemission_list=[torch.nn.Identity()] * 2,
            yemission_mean_list=[zero] * 2, yemission_std_list=[one] * 2,
        )
        old = State(torch.zeros(1, 2, 1), torch.tensor([[0, 1]]), torch.zeros(1, 2, 1),
                    torch.zeros(1, 2, 1))
        transition = torch.tensor([[[0.9, 0.1], [0.2, 0.8]]])
        state, pair = assimilate(model, old, torch.tensor([3.0]), transition,
                                 torch.zeros(1, 2, 2, 1), torch.tensor([0.25]))
        torch.testing.assert_close(pair, transition / 2)
        torch.testing.assert_close(state.y, torch.full((1, 2, 1), 3.0))


if __name__ == "__main__":
    unittest.main()
