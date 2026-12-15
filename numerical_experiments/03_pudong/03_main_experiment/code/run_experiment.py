"""Compare Gurobi, LBBD, and LBBD-BB using the selected Pudong settings."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "code/shared"))
    sys.path.insert(0, str(ROOT.with_name("02_shangchuan") / "code/shared"))
    from run_solver import main
    from selection import selected_risk

    selection = selected_risk()
    main(
        experiment_root=ROOT,
        results_dir=Path(__file__).resolve().parents[1] / "results",
        default_cases="all",
        default_K=[selection["K"]],
        default_rho=[selection["rho"]],
        default_epsilon=[selection["epsilon"]],
        selected_design=selection,
        default_algorithms=["gurobi", "lbbd", "lbbd_bb"],
        default_limit=3600.0,
    )
