"""Run the small-instance risk-parameter sensitivity experiment."""
from pathlib import Path
import sys

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
SHARED = EXPERIMENT_ROOT / "code" / "shared"
sys.path.insert(0, str(SHARED))
from run_solver import main

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    main(
        default_cases=['i011', 'i012', 'i013'],
        default_K=[8],
        default_methods=['p1', 'p2'],
        default_rho=[0.1, 0.3, 0.5, 0.7, 0.9, 0.0],
        default_epsilon=[0.7, 0.8, 0.9, 0.95],
        default_algorithm='lbbd',
        default_limit=300.0,
        default_seed=0,
        zero_rho_baseline_epsilon=0.9,
        results_dir=ROOT / "results",
    )
