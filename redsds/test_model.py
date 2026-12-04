import itertools
import unittest

import torch

from .model import duration_log_probabilities, forward_messages, smoothed_probabilities


class DurationTests(unittest.TestCase):
    def test_forward_and_smoothing_match_path_enumeration(self):
        rng = torch.Generator().manual_seed(9)
        initial = torch.tensor([[0.4, 0.6]]).log()
        evidence = torch.randn((1, 4, 2), generator=rng)
        transitions = torch.randn((1, 4, 2, 2), generator=rng).log_softmax(-1)
        stay, reset = duration_log_probabilities(torch.randn((1, 4, 2, 3), generator=rng))
        messages = forward_messages(initial, evidence, transitions, stay, reset)
        posterior = smoothed_probabilities(messages, evidence, transitions, stay, reset)
        histograms = torch.zeros_like(posterior)
        evidence_total = 0.0
        choices = list(itertools.product(range(2), range(3)))
        for path in itertools.product(choices, repeat=4):
            regime, age = path[0]
            if age != 0:
                continue
            log_joint = initial[0, regime] + evidence[0, 0, regime]
            for t, ((old, old_age), (new, new_age)) in enumerate(zip(path, path[1:]), start=1):
                if new_age == 0:
                    log_joint = log_joint + reset[0, t, old, old_age] + transitions[0, t, old, new]
                elif old == new and new_age == old_age + 1:
                    log_joint = log_joint + stay[0, t, old, old_age]
                else:
                    break
                log_joint = log_joint + evidence[0, t, new]
            else:
                weight = log_joint.exp()
                evidence_total += weight
                for t, (regime, age) in enumerate(path):
                    histograms[0, t, regime, age] += weight
        torch.testing.assert_close(messages[0, -1].exp().sum(), evidence_total)
        torch.testing.assert_close(posterior, histograms / evidence_total)
