# FANET CHNN Clustering Simulator

This repo provides a practical, visual simulation of FANET clustering using a Continuous Hopfield Neural Network (CHNN). It generates cluster-head selections, assigns UAVs to clusters, and produces attractive plots showing the cluster layout and stability metrics.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_simulation.py --steps 12
```

Outputs (snapshots and metrics) are written to the `outputs/` folder.

## What the simulation does

- **Mobility:** UAVs move with bounded velocity in a 3D airspace (X/Y area with altitude).
- **CHNN clustering:** A continuous Hopfield network selects cluster heads based on energy, mobility, and connectivity penalties.
- **Visualization:** Each step generates a snapshot with cluster heads highlighted and links to members, plus a metrics plot for stability and head energy.

## Useful options

- Disable edge links for a cleaner view:

```bash
python src/run_simulation.py --steps 10 --no-edges
```

- Change the simulation parameters in `src/fanet_sim.py` (e.g., UAV count, area size, communication range).
