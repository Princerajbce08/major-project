"""Continuous Hopfield Neural Network (CHNN) for cluster-head selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class CHNNConfig:
    alpha: float = 1.2
    dt: float = 0.08
    max_steps: int = 120
    convergence_tol: float = 1e-3


class ContinuousHopfieldNetwork:
    def __init__(self, config: CHNNConfig) -> None:
        self.config = config

    def run(
        self,
        weights: np.ndarray,
        bias: np.ndarray,
        initial_state: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        u = initial_state.copy()
        v = sigmoid(u)
        for step in range(self.config.max_steps):
            input_sum = weights @ v + bias
            du = -self.config.alpha * u + input_sum
            u_next = u + self.config.dt * du
            v_next = sigmoid(u_next)
            delta = np.linalg.norm(v_next - v)
            u, v = u_next, v_next
            if delta < self.config.convergence_tol:
                return v, step + 1
        return v, self.config.max_steps

    def energy(self, weights: np.ndarray, bias: np.ndarray, state: np.ndarray) -> float:
        v = state
        term1 = -0.5 * v.T @ weights @ v
        term2 = -bias.T @ v
        return float(term1 + term2)
