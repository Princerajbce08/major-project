"""FANET simulation with CHNN-based clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from chnn import CHNNConfig, ContinuousHopfieldNetwork


@dataclass
class SimulationConfig:
    num_uavs: int = 30
    area_size: Tuple[float, float] = (1200.0, 900.0)
    altitude_range: Tuple[float, float] = (80.0, 200.0)
    max_speed: float = 18.0
    comm_range: float = 320.0
    cluster_size_target: int = 6
    mobility_weight: float = 0.8
    energy_weight: float = 1.1
    distance_weight: float = 1.0
    penalty_weight: float = 1.4
    random_seed: int = 7


@dataclass
class ClusterResult:
    heads: List[int]
    assignments: Dict[int, int]
    iterations: int
    stability_score: float
    energy_score: float


class FanetSimulation:
    def __init__(self, config: SimulationConfig, chnn_config: CHNNConfig) -> None:
        self.config = config
        self.chnn = ContinuousHopfieldNetwork(chnn_config)
        self.rng = np.random.default_rng(config.random_seed)
        self.positions = self._init_positions()
        self.velocities = self._init_velocities()
        self.energy = self._init_energy()
        self.previous_heads: List[int] = []

    def _init_positions(self) -> np.ndarray:
        x = self.rng.uniform(0, self.config.area_size[0], self.config.num_uavs)
        y = self.rng.uniform(0, self.config.area_size[1], self.config.num_uavs)
        z = self.rng.uniform(
            self.config.altitude_range[0],
            self.config.altitude_range[1],
            self.config.num_uavs,
        )
        return np.column_stack([x, y, z])

    def _init_velocities(self) -> np.ndarray:
        angles = self.rng.uniform(0, 2 * np.pi, self.config.num_uavs)
        speeds = self.rng.uniform(4.0, self.config.max_speed, self.config.num_uavs)
        vx = speeds * np.cos(angles)
        vy = speeds * np.sin(angles)
        vz = self.rng.uniform(-1.2, 1.2, self.config.num_uavs)
        return np.column_stack([vx, vy, vz])

    def _init_energy(self) -> np.ndarray:
        return self.rng.uniform(0.6, 1.0, self.config.num_uavs)

    def step_mobility(self, dt: float = 1.0) -> None:
        self.positions += self.velocities * dt
        self._apply_boundaries()
        self._drain_energy(dt)

    def _apply_boundaries(self) -> None:
        x_max, y_max = self.config.area_size
        z_min, z_max = self.config.altitude_range
        for idx in range(self.config.num_uavs):
            x, y, z = self.positions[idx]
            if x < 0 or x > x_max:
                self.velocities[idx, 0] *= -1
            if y < 0 or y > y_max:
                self.velocities[idx, 1] *= -1
            if z < z_min or z > z_max:
                self.velocities[idx, 2] *= -1
        self.positions[:, 0] = np.clip(self.positions[:, 0], 0, x_max)
        self.positions[:, 1] = np.clip(self.positions[:, 1], 0, y_max)
        self.positions[:, 2] = np.clip(self.positions[:, 2], z_min, z_max)

    def _drain_energy(self, dt: float) -> None:
        speed = np.linalg.norm(self.velocities, axis=1)
        drain = 0.002 * dt + 0.0004 * speed * dt
        self.energy = np.clip(self.energy - drain, 0.05, 1.0)

    def _distance_matrix(self) -> np.ndarray:
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        return np.linalg.norm(diff, axis=2)

    def _mobility_score(self) -> np.ndarray:
        speed = np.linalg.norm(self.velocities, axis=1)
        return 1.0 - speed / self.config.max_speed

    def _compute_weights(self) -> Tuple[np.ndarray, np.ndarray]:
        dist = self._distance_matrix()
        np.fill_diagonal(dist, 1.0)
        dist_score = np.exp(-dist / self.config.comm_range)
        mobility = self._mobility_score()
        energy = self.energy
        base_bias = (
            self.config.energy_weight * energy
            + self.config.mobility_weight * mobility
        )
        penalty = -self.config.penalty_weight * (
            np.sum(dist < self.config.comm_range, axis=1)
            / self.config.cluster_size_target
        )
        bias = base_bias + penalty
        weights = (
            self.config.distance_weight * dist_score
            - np.eye(self.config.num_uavs)
        )
        return weights, bias

    def cluster(self) -> ClusterResult:
        weights, bias = self._compute_weights()
        initial = self.rng.normal(0.0, 0.4, self.config.num_uavs)
        outputs, steps = self.chnn.run(weights, bias, initial)
        heads = [idx for idx, value in enumerate(outputs) if value > 0.6]
        if not heads:
            heads = [int(np.argmax(outputs))]
        assignments = self._assign_clusters(heads)
        stability = self._cluster_stability(heads)
        energy_score = float(np.mean(self.energy[heads]))
        self.previous_heads = heads
        return ClusterResult(heads, assignments, steps, stability, energy_score)

    def _assign_clusters(self, heads: List[int]) -> Dict[int, int]:
        assignments: Dict[int, int] = {}
        head_positions = self.positions[heads]
        for idx in range(self.config.num_uavs):
            dists = np.linalg.norm(head_positions - self.positions[idx], axis=1)
            nearest_head = heads[int(np.argmin(dists))]
            assignments[idx] = nearest_head
        return assignments

    def _cluster_stability(self, heads: List[int]) -> float:
        if not self.previous_heads:
            return 1.0
        overlap = len(set(heads) & set(self.previous_heads))
        return overlap / max(len(set(heads) | set(self.previous_heads)), 1)
