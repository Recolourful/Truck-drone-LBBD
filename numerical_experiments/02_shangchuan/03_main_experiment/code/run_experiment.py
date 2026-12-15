"""Compare direct Gurobi, LBBD, and LBBD-BB on the K=8 spatial cases."""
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
        default_K=[8],
        default_methods=['p1'],
        default_rho=[0.7],
        default_epsilon=[0.9],
        default_algorithms=['gurobi', 'lbbd', 'lbbd_bb'],
        default_limit=3600.0,
        default_seed=0,
        results_dir=ROOT / "results",
    )
