"""Bouncing Ball synthetic data generator for NCDSSM-LL."""
import numpy as np
import torch


CONTEXT, HORIZON = 100, 200


def bouncing_ball(count: int, seed: int):
    """Elastic reflections at ±1, sampled on a 0.1 s grid (paper Appendix C.1)."""
    rng = np.random.default_rng(seed)
    initial = rng.uniform(-1, 1, (count, 1))
    velocity = rng.uniform(0.05, 0.5, (count, 1)) * rng.choice((-1, 1), size=(count, 1))
    time = np.arange(CONTEXT + HORIZON) / 10
    unwrapped = initial + velocity * time
    clean = 1 - np.abs((unwrapped + 1) % 4 - 2)
    noisy = clean + rng.normal(0, 0.05, clean.shape)
    present = rng.random((count, CONTEXT)) >= 0.8
    return torch.tensor(noisy, dtype=torch.float32), torch.from_numpy(present)


def training_batch(data) -> torch.Tensor:
    value, mask = data
    return torch.stack((value[:, :CONTEXT], mask), dim=-1)
