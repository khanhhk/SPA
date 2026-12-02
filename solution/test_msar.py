import unittest

import numpy as np

from .msar import Model, Update, filtered_paths, forecast_scores, mixture_quantile, transition_posterior
from .run_experiment import BREAK, TRAIN, rolling_origins, simulate_scenarios


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.model = Model(
            np.array([-1.0, 1.0]), 0.4, 0.75,
            np.array([[0.95, 0.05], [0.1, 0.9]]), np.array([0.3, 0.7]),
        )

    def test_pair_posterior_and_impossible_state(self):
        pair = transition_posterior(
            self.model.filtered, self.model.transition, np.log([0.25, 0.75]),
        )
        expected = self.model.filtered[:, None] * self.model.transition * [0.25, 0.75]
        np.testing.assert_allclose(pair, expected / expected.sum())
        unreachable = transition_posterior(np.array([1, 0]), np.eye(2), np.array([-1e5, 0.0]))
        np.testing.assert_array_equal(unreachable, [[1, 0], [0, 0]])

    def test_filter_prefix_and_row_normalization(self):
        y, _ = simulate_scenarios(5)["shift"]
        for update in (Update("fixed"), Update("discount", 5, 0.9), Update("window", 5, window=16)):
            prefix = filtered_paths(y[:BREAK], TRAIN, self.model, update)
            full = filtered_paths(y, TRAIN, self.model, update)
            for a, b in zip(prefix, full):
                np.testing.assert_allclose(a, b[:len(a)])
                np.testing.assert_allclose(b.sum(axis=-1), 1)

    def test_single_gaussian_has_known_crps(self):
        ar = Model(np.array([0.0]), 0.0, 1.0, np.ones((1, 1)), np.ones(1))
        forecast = forecast_scores(np.array([7.0, 0.0]), np.array([0]),
                                   np.ones((1, 1)), np.ones((1, 1, 1)), ar, 1)
        np.testing.assert_allclose(forecast["crps"], (np.sqrt(2) - 1) / np.sqrt(np.pi))
        np.testing.assert_allclose(forecast["pit"], 0.5)
        median = mixture_quantile(0.5, np.ones((1, 1)), np.array([[3.0]]), 1)
        np.testing.assert_allclose(median, 3, atol=3e-10)

    def test_mixture_mean_matches_recursive_expectation(self):
        horizon = 4
        y = np.array([0.2, 0.4, 0.3, 0.2, 0.1])
        alpha = self.model.filtered
        mean = y[0]
        for _ in range(horizon):
            alpha = alpha @ self.model.transition
            mean = self.model.phi * mean + alpha @ self.model.intercept
        scored = forecast_scores(y, np.array([0]), self.model.filtered[None],
                                  self.model.transition[None], self.model, horizon)
        np.testing.assert_allclose(scored["mean"], mean)

    def test_test_origins_begin_after_selection(self):
        h4 = rolling_origins(fit_end=20, target_stop=100, horizon=4)
        self.assertEqual(h4[0], 19)
        self.assertEqual(h4[-1] + 4, 99)
        self.assertEqual(len(h4), 77)


if __name__ == "__main__":
    unittest.main()
