"""Visualization utilities for the FANET simulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from fanet_sim import ClusterResult, FanetSimulation


@dataclass
class PlotConfig:
    show_edges: bool = True
    annotate_heads: bool = True
    cmap: str = "viridis"


def _color_map(num_uavs: int, assignments: Dict[int, int]) -> List[int]:
    head_to_color = {}
    colors = []
    current_color = 0
    for idx in range(num_uavs):
        head = assignments[idx]
        if head not in head_to_color:
            head_to_color[head] = current_color
            current_color += 1
        colors.append(head_to_color[head])
    return colors


def plot_snapshot(
    sim: FanetSimulation,
    result: ClusterResult,
    output_path: Path,
    plot_config: PlotConfig,
    title: str,
) -> None:
    positions = sim.positions
    heads = result.heads
    assignments = result.assignments
    colors = _color_map(sim.config.num_uavs, assignments)

    fig, ax = plt.subplots(figsize=(11, 7))
    scatter = ax.scatter(
        positions[:, 0],
        positions[:, 1],
        c=colors,
        s=60,
        cmap=plot_config.cmap,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.6,
    )
    head_positions = positions[heads]
    ax.scatter(
        head_positions[:, 0],
        head_positions[:, 1],
        s=180,
        marker="*",
        c="gold",
        edgecolors="black",
        linewidths=0.9,
        label="Cluster Heads",
    )

    if plot_config.show_edges:
        for idx in range(sim.config.num_uavs):
            head = assignments[idx]
            if idx == head:
                continue
            hx, hy = positions[head, 0], positions[head, 1]
            ax.plot(
                [positions[idx, 0], hx],
                [positions[idx, 1], hy],
                color="gray",
                alpha=0.35,
                linewidth=0.6,
            )

    if plot_config.annotate_heads:
        for head in heads:
            ax.annotate(
                f"CH {head}",
                (positions[head, 0], positions[head, 1]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=9,
                color="black",
            )

    ax.set_title(title)
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_xlim(0, sim.config.area_size[0])
    ax.set_ylim(0, sim.config.area_size[1])
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Cluster Assignment")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_metrics(
    time_steps: List[int],
    stability: List[float],
    energy: List[float],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(time_steps, stability, label="Cluster Head Stability", linewidth=2.2)
    ax.plot(time_steps, energy, label="Head Energy Level", linewidth=2.2)
    ax.set_xlabel("Simulation Step")
    ax.set_ylabel("Score")
    ax.set_title("CHNN Clustering Health Metrics")
    ax.grid(alpha=0.25)
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
