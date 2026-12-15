"""Read the diagnostic K and record the reviewed P1 sensitivity settings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTICS = ROOT / "data/processed/diagnostics"
PARAMETERS = ROOT / "code/shared/experiment_parameters.json"
RISK_SELECTION = ROOT / "code/shared/risk_selection.json"
CASES = ("i011", "i012", "i013")
RHOS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9)
EPSILONS = (0.7, 0.8, 0.9, 0.95)


def selected_k():
    return json.loads((DIAGNOSTICS / "scenario_selection.json").read_bytes())["K"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_risk():
    record = json.loads(RISK_SELECTION.read_bytes())
    summary = ROOT / record["summary"]
    catalog = ROOT / "data/instances/instance_manifest.json"
    if (record["K"] != selected_k() or record["parameters_sha256"] != sha256(PARAMETERS)
            or record["summary_sha256"] != sha256(summary)
            or record["catalog_sha256"] != sha256(catalog)):
        raise ValueError("Risk selection is stale. Review the current sensitivity results.")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed 01 sensitivity run directory")
    parser.add_argument("--rho", type=float, default=0.7, choices=RHOS)
    parser.add_argument("--epsilon", type=float, default=0.9, choices=EPSILONS)
    parser.add_argument("--reason", required=True, help="reason for the choice after reviewing the results")
    args = parser.parse_args()
    if not args.reason.strip():
        parser.error("--reason must describe the sensitivity review")
    k = selected_k()
    summary = args.run.resolve() / "summary.csv"
    info = json.loads((summary.parent / "run_info.json").read_bytes())
    parameters_sha256 = sha256(PARAMETERS)
    if info["parameter_table_sha256"] != parameters_sha256:
        parser.error("Sensitivity run used a different parameter table")
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        rows = {(row["instance"], float(row["method_rho"]), float(row["method_epsilon"])): row
                for row in csv.DictReader(stream) if row["algorithm"] == "lbbd" and row["method"] == "p1"}
    catalog = ROOT / "data/instances/instance_manifest.json"
    cases = json.loads(catalog.read_bytes())["instances"]
    paths = {row["case_id"]: row for row in cases if row["K"] == k}
    parameters = json.loads(PARAMETERS.read_bytes())
    gamma = parameters["calibration"]["radii_by_K"][str(k)]["p1"]["gamma"]
    for case in CASES:
        instance_hash = sha256(catalog.parent / paths[case]["instance"])
        matrix_hash = sha256(catalog.parent / paths[case]["flight_matrix"])
        for rho in RHOS:
            for epsilon in ((0.9,) if rho == 0 else EPSILONS):
                row = rows.get((f"{case}_K{k}", rho, epsilon))
                if not row or row["input_sha256"] != instance_hash or not row["objective"]:
                    parser.error(f"Missing usable P1 result for {case}, K={k}, rho={rho}, epsilon={epsilon}")
                name = f"{case}_K{k}_p1_lbbd_rho{rho:g}_eps{epsilon:g}".replace(".", "p")
                result = json.loads((summary.parent / f"{name}.json").read_bytes())
                if result["flight_matrix_sha256"] != matrix_hash:
                    parser.error(f"Sensitivity run used a different flight matrix for {name}")
                if result["risk_parameters"] != dict(rho=rho, epsilon=epsilon, gamma=gamma, psi=0.0, radius=0.0):
                    parser.error(f"Sensitivity run overrides the calibrated risk settings for {name}")
    if args.rho == 0 and args.epsilon != 0.9:
        parser.error("The selected risk pair is absent from the sensitivity run")
    summary_path = summary.relative_to(ROOT) if summary.is_relative_to(ROOT) else summary
    record = dict(K=k, rho=args.rho, epsilon=args.epsilon, reason=args.reason,
                  summary=str(summary_path), summary_sha256=sha256(summary),
                  parameters_sha256=parameters_sha256, catalog_sha256=sha256(catalog))
    RISK_SELECTION.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(RISK_SELECTION)


if __name__ == "__main__":
    main()
