"""Solve matched P1/P2 pairs with radii calibrated separately for each K."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "code/shared"))
    sys.path.insert(0, str(ROOT.with_name("02_shangchuan") / "code/shared"))
    from run_solver import main
    from selection import RISK_SELECTION, selected_risk
    from summarize_pairs import summarize

    selection = selected_risk() if RISK_SELECTION.is_file() else {"rho": 0.7, "epsilon": 0.9}
    output = main(
        experiment_root=ROOT,
        results_dir=Path(__file__).resolve().parents[1] / "results",
        default_cases="all",
        default_K=[4, 8, 16, 32],
        default_methods=["p1", "p2"],
        default_rho=[selection["rho"]],
        default_epsilon=[selection["epsilon"]],
        match_norm_radii=True,
    )
    summarize(output, ROOT)
