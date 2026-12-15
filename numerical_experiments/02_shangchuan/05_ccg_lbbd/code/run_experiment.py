"""Compare unified-model CCG with the existing K=8 P1-LBBD main experiment."""

from __future__ import annotations

import argparse
from datetime import datetime
import getpass
import json
from pathlib import Path
import sys
import time

import numpy as np


CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = CODE_DIR.parent
SHANGCHUAN_DIR = EXPERIMENT_DIR.parent
SHARED_DIR = SHANGCHUAN_DIR / "code" / "shared"
PACKAGE_DIR = Path(__file__).resolve().parents[4] / "model" / "python"
sys.path.insert(0, str(SHARED_DIR))
sys.path.insert(0, str(PACKAGE_DIR))

import run_solver
from ccg import solve


MAIN_RUN = SHANGCHUAN_DIR / "03_main_experiment" / "results" / "run_20261210_223642"
BASELINE_SETTINGS = dict(rho=0.7, epsilon=0.9)
CSV_FIELDS = [
    "instance", "ccg_status", "ccg_objective", "ccg_bound", "ccg_gap",
    "ccg_runtime_seconds", "ccg_iterations", "generated_scenarios",
    "lbbd_status", "lbbd_objective", "lbbd_bound", "lbbd_gap",
    "lbbd_runtime_seconds", "objective_difference", "time_reduction_percent",
    "input_sha256", "error",
]


def read_json(path: Path):
    return json.loads(path.read_bytes())


def write_json(path: Path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(run_solver.json_safe(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_summary(path: Path, records):
    import csv

    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def load_inputs(case, catalog, operations, k=8):
    raw_path, flight_path = catalog[case, k]
    raw = read_json(raw_path)
    with np.load(flight_path) as saved:
        expected_limit = min(operations["horizon_min"], operations["endurance_min"])
        expected_speeds = [operations["loaded_airspeed_ms"], operations["empty_airspeed_ms"]]
        if (saved["flight_time_limit_min"].item() != expected_limit
                or not np.array_equal(saved["airspeeds_ms"], expected_speeds)):
            raise ValueError(f"{case}: flight matrix does not match the main-run configuration")
        matrices = {name: saved[name].copy() for name in ("flight_u", "flight_v", "flight_E")}
    data = run_solver.make_solver_data(raw, matrices, operations)
    recomputed = run_solver.common.flights(data)
    for name, original, rebuilt in zip(("flight_u", "flight_v", "flight_E"), matrices.values(), recomputed):
        compare = np.array_equal if name == "flight_E" else np.allclose
        if not compare(original, rebuilt):
            raise ValueError(f"{case}: shared CCG/LBBD flight preprocessing mismatch for {name}")
    return raw_path, flight_path, data


def validate_baseline(case, raw_path, flight_path, main_run, k, settings):
    name = f"{case}_K{k}_p1_lbbd_rho{settings['rho']:g}_eps{settings['epsilon']:g}".replace(".", "p")
    record_path = main_run / f"{name}.json"
    record = read_json(record_path)
    if record["algorithm"] != "lbbd" or record["method"] != "p1":
        raise ValueError(f"{case}: main-run record is not the P1-LBBD baseline")
    if record["risk_parameters"] != settings:
        raise ValueError(f"{case}: P1 risk settings differ from the main experiment")
    if (record["input_sha256"] != run_solver.sha256(raw_path)
            or record["flight_matrix_sha256"] != run_solver.sha256(flight_path)):
        raise ValueError(f"{case}: P1-LBBD baseline inputs changed")
    return record


def make_row(case, ccg_record, baseline, input_hash, error=None):
    ccg_result = ccg_record.get("solver_result", {})
    lbbd_result = baseline.get("solver_result", {})
    ccg_objective = ccg_result.get("objective")
    lbbd_objective = lbbd_result.get("objective")
    both_optimal = (ccg_record.get("status_label") == "optimal"
                    and baseline.get("status_label") == "optimal")
    return dict(
        instance=case,
        ccg_status=ccg_record.get("status_label"),
        ccg_objective=ccg_objective,
        ccg_bound=ccg_result.get("bound"),
        ccg_gap=ccg_result.get("gap"),
        ccg_runtime_seconds=ccg_record.get("runtime_seconds"),
        ccg_iterations=ccg_result.get("iterations"),
        generated_scenarios=len(ccg_result.get("generated_scenarios", [])),
        lbbd_status=baseline.get("status_label"),
        lbbd_objective=lbbd_objective,
        lbbd_bound=lbbd_result.get("bound"),
        lbbd_gap=lbbd_result.get("gap"),
        lbbd_runtime_seconds=baseline.get("runtime_seconds"),
        objective_difference=(ccg_objective - lbbd_objective
                              if both_optimal and ccg_objective is not None
                              and lbbd_objective is not None else None),
        time_reduction_percent=(
            100 * (baseline["runtime_seconds"] - ccg_record["runtime_seconds"])
            / baseline["runtime_seconds"]
            if baseline.get("runtime_seconds", 0) and ccg_record.get("runtime_seconds") is not None
            else None
        ),
        input_sha256=input_hash,
        error=error,
    )


def main(experiment_root=SHANGCHUAN_DIR):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", help="case IDs; defaults to all 50 main-study cases")
    parser.add_argument("--limit", type=float, default=3600.,
                        help="total wall-clock limit per CCG instance in seconds")
    parser.add_argument("--master-cap", type=float, default=900.,
                        help="maximum time for one restricted-master solve")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", help="output folder name")
    parser.add_argument("--main-run", type=Path,
                        default=MAIN_RUN if experiment_root == SHANGCHUAN_DIR else None)
    args = parser.parse_args()
    if args.limit <= 0 or args.master_cap <= 0:
        parser.error("The instance time limit and restricted-master cap must be positive")
    if getpass.getuser() != "32663":
        parser.error("Run Gurobi experiments in the licensed Windows user session 32663.")

    if args.main_run is None:
        parser.error("--main-run is required")
    parameter_path = experiment_root / "code/shared/experiment_parameters.json"
    parameter_bytes = parameter_path.read_bytes()
    parameters = json.loads(parameter_bytes)
    main_info = read_json(args.main_run / "run_info.json")
    k = main_info.get("scenario_count", 8)
    if run_solver.sha256(parameter_path) != main_info["parameter_table_sha256"]:
        parser.error("Current operation parameters differ from the main experiment.")
    catalog = run_solver.instance_catalog(experiment_root / "data/instances")
    available = sorted(case for case, count in catalog if count == k)
    cases = available if args.case is None else sorted(set(args.case))
    unknown = sorted(set(cases) - set(available))
    if unknown:
        parser.error(f"Unknown K={k} cases: {unknown}")

    import gurobipy as gp

    smoke = gp.Model("ccg_lbbd_license_check")
    smoke.dispose()
    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output = experiment_root / "05_ccg_lbbd/results" / run_id
    output.mkdir(parents=True, exist_ok=False)
    log_dir = output / "logs"
    log_dir.mkdir()
    settings = {
        "rho": main_info.get("rho", BASELINE_SETTINGS["rho"]),
        "epsilon": main_info.get("epsilon", BASELINE_SETTINGS["epsilon"]),
        "gamma": parameters["calibration"]["radii_by_K"][str(k)]["p1"]["gamma"],
        "psi": 0.0,
        "radius": 0.0,
    }
    run_info = dict(
        run_id=run_id,
        started_at=datetime.now().astimezone().isoformat(),
        user=getpass.getuser(),
        python=sys.executable,
        gurobi_version=list(gp.gurobi.version()),
        input_parameter_sha256=run_solver.sha256(parameter_path),
        main_run_id=main_info["run_id"],
        scenario_count=k,
        algorithm="scenario-generation CCG",
        comparison_algorithm="P1-LBBD from the existing 03 main experiment",
        method="p1",
        settings=settings,
        seed=args.seed,
        thread_setting=0,
        time_limit_per_instance=args.limit,
        restricted_master_cap=args.master_cap,
        optimality_tolerance=1e-6,
        adversarial_support_tolerance=1e-9,
        ccg_code_sha256={
            "ccg.py": run_solver.sha256(CODE_DIR / "ccg.py"),
            "run_experiment.py": run_solver.sha256(Path(__file__)),
        },
        requested_cases=cases,
        completed_cases=[],
    )
    write_json(output / "run_info.json", run_info)
    rows = []
    for index, case in enumerate(cases, 1):
        raw_path, flight_path = catalog[case, k]
        started = time.perf_counter()
        baseline = validate_baseline(case, raw_path, flight_path, args.main_run, k, settings)
        input_hash = run_solver.sha256(raw_path)
        try:
            (log_dir / case).mkdir()
            _, _, data = load_inputs(case, catalog, parameters["operations"], k)
            result = solve(
                data, "p1", settings, limit=args.limit, seed=args.seed,
                log_dir=log_dir / case, master_cap=args.master_cap,
            )
            record = dict(
                instance=case, algorithm="ccg", method="p1", seed=args.seed,
                threads=0, time_limit_seconds=args.limit,
                risk_parameters=settings, input_sha256=input_hash,
                flight_matrix_sha256=run_solver.sha256(flight_path),
                runtime_seconds=result["runtime"],
                wall_clock_seconds=time.perf_counter() - started,
                solver_result=result,
                status_label="optimal" if result["status"] == 2 else "not_converged",
            )
            record["solver_result"]["runtime"] = record["runtime_seconds"]
        except Exception as error:
            record = dict(
                instance=case, algorithm="ccg", method="p1", seed=args.seed,
                threads=0, time_limit_seconds=args.limit,
                risk_parameters=settings, input_sha256=input_hash,
                flight_matrix_sha256=run_solver.sha256(flight_path),
                runtime_seconds=time.perf_counter() - started,
                wall_clock_seconds=time.perf_counter() - started,
                status_label="error", error=repr(error),
            )
        name = f"{case}_K{k}_ccg_rho{settings['rho']:g}_eps{settings['epsilon']:g}".replace(".", "p")
        write_json(output / f"{name}.json", record)
        rows.append(make_row(case, record, baseline, input_hash, record.get("error")))
        write_summary(output / "comparison.csv", rows)
        run_info["completed_cases"].append(case)
        run_info["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(output / "run_info.json", run_info)
        print(f"{index}/{len(cases)} {case}: {record['status_label']}", flush=True)
    run_info["completed_at"] = datetime.now().astimezone().isoformat()
    write_json(output / "run_info.json", run_info)
    print(output, flush=True)


if __name__ == "__main__":
    main()
