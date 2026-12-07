"""The cross-entropy method over a sequence of action steps.

Each iteration draws n_samples action sequences from a diagonal Gaussian (the first sample is the current mean),
clips every dimension group to its box, scores the sequences, and refits mean and standard deviation to the n_elite
lowest-cost samples. The returned plan is the final mean, not the best sample.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

# The DROID offline protocol (JEPA-WMs, Terver et al. 2025): 300 samples, 15 iterations, 10 elites, initial standard
# deviation 0.1 on every dimension, positions and rotations clipped to +-0.1, the gripper to +-0.75.
DEFAULT_CLIP = (((0, 1, 2, 3, 4, 5), 0.1), ((6,), 0.75))


def cem(cost_fn: Callable[[np.ndarray], np.ndarray], generator: torch.Generator, horizon: int, action_dim: int = 7,
        n_samples: int = 300, n_iters: int = 15, n_elite: int = 10, init_std: float = 0.1,
        clip: Sequence = DEFAULT_CLIP):
    """cost_fn: (n_samples, horizon, action_dim) float64 array -> (n_samples,) costs.
    -> (plan (horizon, action_dim), the lowest cost of every iteration)."""
    mu = torch.zeros(horizon, action_dim, dtype=torch.float64)
    sd = torch.full((horizon, action_dim), float(init_std), dtype=torch.float64)
    best = []
    for _ in range(int(n_iters)):
        noise = torch.randn(horizon, n_samples, action_dim, generator=generator, dtype=torch.float64)
        x = mu[:, None] + sd[:, None] * noise                     # (horizon, n_samples, action_dim)
        x[:, 0] = mu
        for dims, bound in clip:
            d = list(dims)
            x[:, :, d] = x[:, :, d].clamp(-bound, bound)
        cost = torch.as_tensor(np.asarray(cost_fn(x.permute(1, 0, 2).numpy())), dtype=torch.float64)
        best.append(float(cost.min()))
        elite = x[:, torch.topk(-cost, n_elite).indices]           # (horizon, n_elite, action_dim)
        mu, sd = elite.mean(1), elite.std(1)
    return mu.numpy(), best
