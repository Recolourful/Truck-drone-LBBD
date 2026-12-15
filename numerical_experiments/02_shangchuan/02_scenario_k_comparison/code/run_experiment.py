"""Compare K=4, 8, 16, and 32 scenarios on all 50 spatial cases."""
from pathlib import Path
import sys

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
SHARED = EXPERIMENT_ROOT / "code" / "shared"
sys.path.insert(0, str(SHARED))
from run_solver import main

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    main(
        default_cases='all',
        default_K=[4, 8, 16, 32],
        default_methods=['p1'],
        default_rho=[0.7],
        default_epsilon=[0.9],
        default_algorithm='lbbd',
        default_limit=300.0,
        default_seed=0,
        results_dir=ROOT / "results",
    )
