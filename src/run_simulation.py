"""Run a CHNN-based FANET clustering simulation and generate visuals."""

from __future__ import annotations

import argparse
from pathlib import Path

from chnn import CHNNConfig
from fanet_sim import FanetSimulation, SimulationConfig
from visualize import PlotConfig, plot_metrics, plot_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FANET CHNN clustering simulator")
    parser.add_argument("--steps", type=int, default=10, help="Simulation steps")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Output directory",
    )
    parser.add_argument(
        "--no-edges",
        action="store_true",
        help="Disable cluster edge lines",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim_config = SimulationConfig()
    chnn_config = CHNNConfig()
    sim = FanetSimulation(sim_config, chnn_config)
    plot_config = PlotConfig(show_edges=not args.no_edges)

    stability_scores = []
    energy_scores = []
    time_steps = []

    for step in range(args.steps):
        result = sim.cluster()
        title = (
            f"CHNN FANET Clustering | Step {step + 1} | "
            f"Heads: {len(result.heads)} | "
            f"Stability: {result.stability_score:.2f} | "
            f"Head Energy: {result.energy_score:.2f}"
        )
        output_path = args.output / f"snapshot_{step + 1:02d}.png"
        plot_snapshot(sim, result, output_path, plot_config, title)
        stability_scores.append(result.stability_score)
        energy_scores.append(result.energy_score)
        time_steps.append(step + 1)
        sim.step_mobility()

    metrics_path = args.output / "metrics.png"
    plot_metrics(time_steps, stability_scores, energy_scores, metrics_path)
    print(f"Saved snapshots and metrics to {args.output}")


if __name__ == "__main__":
    main()
