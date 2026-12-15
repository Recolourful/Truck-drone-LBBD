"""Run the Pudong parameter sensitivity experiment."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "code/shared"))
    sys.path.insert(0, str(ROOT.with_name("02_shangchuan") / "code/shared"))
    from run_solver import main
    from selection import CASES, EPSILONS, RHOS, selected_k

    main(
        experiment_root=ROOT,
        results_dir=Path(__file__).resolve().parents[1] / "results",
        default_cases=list(CASES),
        default_K=[selected_k()],
        default_methods=["p1", "p2"],
        default_rho=list(RHOS),
        default_epsilon=list(EPSILONS),
        zero_rho_baseline_epsilon=0.9,
    )
