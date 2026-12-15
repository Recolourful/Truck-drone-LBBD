"""Run one or more allow-cancel DRO instances and save complete run records."""
from __future__ import annotations

import argparse
import hashlib
import json
import getpass
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "instances"
PARAMETER_FILE = Path(__file__).with_name("experiment_parameters.json")
PACKAGE_DIR = ROOT.parents[1] / "model" / "python"
sys.path.insert(0, str(PACKAGE_DIR))

from allow_drop_lbbd import common, strengthened, strengthened_bb  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def instance_catalog(input_dir: Path = INPUT_DIR) -> dict:
    rows = json.loads((input_dir / "instance_manifest.json").read_text(encoding="utf-8"))["instances"]
    return {
        (row["case_id"], row["K"]): (input_dir / row["instance"], input_dir / row["flight_matrix"])
        for row in rows
    }


def make_solver_data(raw: dict, flight_matrix: dict, operations: dict | None = None) -> dict:
    if operations is None:
        operations = json.loads(PARAMETER_FILE.read_bytes())["operations"]
    units = raw["units"]
    penalties = operations["penalties"]
    if (units["distance"], units["time"], units["wind"]) != ("km", "minutes", "m/s"):
        raise ValueError("Solver inputs require coordinates in km, time in minutes and wind in m/s.")
    penalty_time = units.get("penalty_time")
    if penalty_time is None and units["cost"] == "legacy monetary units":
        # The workbook rates were multiplied by hours in the original model.
        penalty_time = penalties["legacy_rate_time_unit"]
    if penalty_time not in {"hours", "minutes"}:
        raise ValueError("Declare early/late penalty rate units as hours or minutes in units.penalty_time.")
    minutes_per_penalty_unit = 60.0 if penalty_time == "hours" else 1.0
    centers = np.asarray(raw["center_xy"], dtype=float)
    customers = np.asarray(raw["demand_xy"], dtype=float)
    distance = np.linalg.norm(centers, axis=1)
    def penalty(setting, instance_field, divisor=1.0):
        fixed = penalties[setting]
        if fixed is not None:
            return np.full(len(customers), fixed, dtype=float)
        return np.asarray(raw[instance_field], dtype=float) / divisor

    unassigned = penalty("unassigned_cost_per_customer", "unassigned_penalty")
    cancellation_cost = penalties["cancellation_cost_per_customer"]
    cancellation = unassigned.copy() if cancellation_cost is None else np.full(len(customers), cancellation_cost, dtype=float)
    return {
        "centers": centers,
        "customers": customers,
        "volume": np.asarray(raw["demand_volume"], dtype=float),
        "weight": np.asarray(raw["demand_weight"], dtype=float),
        "truck_volume": np.asarray(raw["truck_volume_capacity"], dtype=float),
        "truck_weight": np.asarray(raw["truck_weight_capacity"], dtype=float),
        "truck_fixed": operations["truck_fixed_cost"],
        "truck_per_min": operations["truck_cost_per_hour"] / 60.0,
        "truck_minutes": distance / (operations["truck_speed_ms"] * 0.06),
        "unassigned": unassigned,
        "cancellation": cancellation,
        "early": penalty("early_cost_per_min", "early_penalty", minutes_per_penalty_unit),
        "late": penalty("late_cost_per_min", "late_penalty", minutes_per_penalty_unit),
        "window_open": np.asarray(raw["window_open"], dtype=float),
        "window_close": np.asarray(raw["window_close"], dtype=float),
        "winds": np.column_stack((raw["wind_east_ms"], raw["wind_north_ms"])),
        "probabilities": np.asarray(raw["nominal_probabilities"], dtype=float),
        "airspeed": operations["loaded_airspeed_ms"],
        "empty_airspeed": operations["empty_airspeed_ms"],
        "horizon": operations["horizon_min"],
        "endurance": operations["endurance_min"],
        "drone_per_min": operations["drone_cost_per_hour"] / 60.0,
        "service_radius": operations["service_radius_km"],
        "flight_u": flight_matrix["flight_u"],
        "flight_v": flight_matrix["flight_v"],
        "flight_E": flight_matrix["flight_E"],
    }


def main(
    default_cases=None,
    default_K=None,
    default_methods=None,
    default_rho=None,
    default_epsilon=None,
    results_dir=None,
    default_algorithm="lbbd",
    default_algorithms=None,
    default_limit=300.0,
    default_seed=0,
    zero_rho_baseline_epsilon=None,
    experiment_root: Path = ROOT,
    selected_design=None,
    match_norm_radii=False,
) -> Path:
    parameter_file = experiment_root / "code/shared/experiment_parameters.json"
    parameter_bytes = parameter_file.read_bytes()
    parameters = json.loads(parameter_bytes)
    radii = parameters["calibration"]["radii_by_K"]
    operations = parameters["operations"]
    catalog = instance_catalog(experiment_root / "data/instances")
    if default_cases == "all":
        default_cases = sorted({case for case, _ in catalog})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", default=default_cases or ["i011"], help="case IDs, for example i011 i012")
    parser.add_argument("--K", nargs="+", type=int, choices=sorted(map(int, radii)), default=default_K or [4])
    parser.add_argument("--method", nargs="+", choices=["nominal", "ro", "p1", "p2", "wasserstein"], default=default_methods or ["p1"])
    parser.add_argument(
        "--algorithm",
        nargs="+",
        choices=["gurobi", "lbbd", "lbbd_bb"],
        default=default_algorithms or [default_algorithm],
        help="algorithms to run sequentially; gurobi is the direct monolithic MIP",
    )
    parser.add_argument("--limit", type=float, default=default_limit, help="seconds per instance-method-algorithm task")
    parser.add_argument("--seed", type=int, default=default_seed)
    parser.add_argument("--rho", nargs="+", type=float, default=default_rho or [0.7])
    parser.add_argument("--epsilon", nargs="+", type=float, default=default_epsilon or [0.9])
    parser.add_argument("--gamma", type=float, help="P1/P2 L1 radius; defaults to the K-specific calibration")
    parser.add_argument("--psi", type=float, help="P2 infinity radius; defaults to the K-specific calibration")
    parser.add_argument("--radius", type=float, help="Wasserstein radius in the wind-vector distance units")
    parser.add_argument("--run-id", help="new output folder name; defaults to a timestamp")
    args = parser.parse_args()
    if match_norm_radii and (
        len(args.method) != 2 or set(args.method) != {"p1", "p2"}
        or args.gamma is not None or args.psi is not None or args.radius is not None
    ):
        parser.error("Matched comparison requires P1 and P2 with the configured per-K radii.")
    if selected_design is not None and (
        args.K != [selected_design["K"]]
        or args.rho != [selected_design["rho"]]
        or args.epsilon != [selected_design["epsilon"]]
        or args.method != ["p1"]
        or args.gamma is not None
        or args.psi is not None
        or args.radius is not None
    ):
        parser.error("Use the reviewed K and risk settings for the main experiment.")
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if any(value < 0 or value > 1 for value in args.rho) or any(
        value < 0 or value >= 1 for value in args.epsilon
    ):
        parser.error("rho must be in [0,1] and epsilon in [0,1)")

    baseline_epsilon = zero_rho_baseline_epsilon
    collapse_zero_rho = baseline_epsilon is not None
    if collapse_zero_rho and baseline_epsilon not in args.epsilon:
        baseline_epsilon = args.epsilon[0]
    risk_pairs = [
        (rho, epsilon)
        for rho in args.rho
        for epsilon in ([baseline_epsilon] if collapse_zero_rho and rho == 0 else args.epsilon)
    ]
    tasks = []
    # Keep algorithms in the outer loop so a complete algorithm batch finishes
    # before the next algorithm starts (e.g., all Gurobi tasks, then all LBBD).
    for algorithm in args.algorithm:
        for case in args.case:
            for k in args.K:
                instance_id = f"{case}_K{k}"
                if (case, k) not in catalog:
                    parser.error(f"Unknown instance {instance_id}. See data/instances/instance_manifest.json.")
                path, flight_path = catalog[case, k]
                for input_path in (path, flight_path):
                    if not input_path.is_file():
                        raise FileNotFoundError(f"Missing input {input_path}. Run data/processed/code/build_instances.py.")
                for method in args.method:
                    for rho, epsilon in risk_pairs:
                        tasks.append((instance_id, path, flight_path, method, rho, epsilon, algorithm))

    if getpass.getuser() != "32663":
        parser.error("Run Gurobi experiments in the licensed Windows user session 32663.")
    import gurobipy as gp

    smoke = gp.Model("license_smoke_test")
    smoke.dispose()
    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    task_results_dir = Path(results_dir) if results_dir else experiment_root / "03_main_experiment" / "results"
    if not task_results_dir.is_absolute():
        task_results_dir = experiment_root / task_results_dir
    task_results_dir.mkdir(parents=True, exist_ok=True)
    output = task_results_dir / run_id
    output.mkdir(parents=True, exist_ok=False)
    records = []
    started_at = datetime.now().astimezone().isoformat()
    for task_index, (instance_id, path, flight_path, method, rho, epsilon, algorithm) in enumerate(tasks, start=1):
        raw = json.loads(path.read_text(encoding="utf-8"))
        with np.load(flight_path) as matrices:
            flight_time_limit = min(operations["horizon_min"], operations["endurance_min"])
            airspeeds = [operations["loaded_airspeed_ms"], operations["empty_airspeed_ms"]]
            if (
                "flight_time_limit_min" not in matrices
                or matrices["flight_time_limit_min"].item() != flight_time_limit
                or not np.array_equal(matrices["airspeeds_ms"], airspeeds)
            ):
                raise ValueError(
                    f"Flight matrix {flight_path} does not match the configured time limit or airspeeds. "
                    "Rebuild it with data/processed/code/build_instances.py --force."
                )
            flight_matrix = {name: matrices[name].copy() for name in ("flight_u", "flight_v", "flight_E")}
        data = make_solver_data(raw, flight_matrix, operations)
        k = len(data["probabilities"])
        calibration = radii[str(k)].get(method, {})
        gamma = args.gamma if args.gamma is not None else calibration.get("gamma", 0.0)
        if match_norm_radii:
            gamma = radii[str(k)]["p1"]["gamma"]
        psi = 0.0 if method == "p1" else (
            args.psi if args.psi is not None else calibration.get("psi", 0.0)
        )
        if method == "wasserstein" and args.radius is None:
            raise ValueError("--radius is required for Wasserstein runs and must be calibrated separately")
        settings = {
            "rho": rho,
            "epsilon": epsilon,
            "gamma": gamma,
            "psi": psi,
            "radius": args.radius if args.radius is not None else 0.0,
        }
        task_id = f"{instance_id}_{method}_{algorithm}_rho{rho:g}_eps{epsilon:g}".replace(".", "p")
        log_path = output / f"{task_id}.log"
        started = time.perf_counter()
        try:
            if algorithm == "gurobi":
                result = common.monolithic(
                    data, method, settings, limit=args.limit, seed=args.seed
                )
            elif algorithm == "lbbd":
                result = strengthened.solve(
                    data, method, settings, limit=args.limit, seed=args.seed, log=str(log_path)
                )
            elif algorithm == "lbbd_bb":
                result = strengthened_bb.solve(
                    data, method, settings, limit=args.limit, seed=args.seed, log=str(log_path)
                )
            record = {
                "instance": instance_id,
                "flight_matrix_sha256": sha256(flight_path),
                "input_sha256": sha256(path),
                "method": method,
                "algorithm": algorithm,
                "risk_parameters": settings,
                "seed": args.seed,
                "threads": 0,
                "time_limit_seconds": args.limit,
                "runtime_seconds": time.perf_counter() - started,
                "gurobi_version": list(gp.gurobi.version()),
                "solver_result": result,
                "log_file": log_path.name if log_path.exists() else None,
                "status_label": "optimal" if result.get("status") == 2 else "nonoptimal_or_time_limit",
            }
        except Exception as error:
            record = {
                "instance": instance_id,
                "flight_matrix_sha256": sha256(flight_path),
                "input_sha256": sha256(path),
                "method": method,
                "algorithm": algorithm,
                "risk_parameters": settings,
                "seed": args.seed,
                "threads": 0,
                "time_limit_seconds": args.limit,
                "runtime_seconds": time.perf_counter() - started,
                "status_label": "error",
                "error": repr(error),
                "log_file": log_path.name if log_path.exists() else None,
            }
        records.append(record)
        (output / f"{task_id}.json").write_text(
            json.dumps(json_safe(record), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(f"{task_index}/{len(tasks)} {task_id}: {record['status_label']}", flush=True)

    csv_fields = [
        "instance", "method", "algorithm", "status_label", "objective", "bound", "gap",
        "runtime_seconds", "time_limit_seconds", "seed", "input_sha256", "error",
    ]
    if experiment_root != ROOT:
        csv_fields.extend(("method_rho", "method_epsilon"))
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            solver_result = record.get("solver_result", {})
            writer.writerow(
                {
                    **record,
                    "objective": solver_result.get("objective"),
                    "bound": solver_result.get("bound"),
                    "gap": solver_result.get("gap"),
                    "method_rho": record["risk_parameters"]["rho"],
                    "method_epsilon": record["risk_parameters"]["epsilon"],
                }
            )

    summary = {
        "run_id": run_id,
        "parameter_table_sha256": hashlib.sha256(parameter_bytes).hexdigest(),
        "started_at": started_at,
        "python": sys.executable,
        "user": getpass.getuser(),
        "gurobi_version": list(gp.gurobi.version()),
        "algorithms": args.algorithm,
        "planned_tasks": len(tasks),
        "completed_tasks": len(records),
        "records": [
            f"{r['instance']}_{r['method']}_{r['algorithm']}_rho{r.get('risk_parameters', {}).get('rho', 0):g}_eps{r.get('risk_parameters', {}).get('epsilon', 0):g}".replace(".", "p") + ".json"
            for r in records
        ],
    }
    if len(args.K) == len(args.rho) == len(args.epsilon) == 1:
        summary["scenario_count"] = args.K[0]
        summary["rho"] = args.rho[0]
        summary["epsilon"] = args.epsilon[0]
    if selected_design is not None:
        summary["reviewed_design"] = selected_design
    if match_norm_radii:
        summary["ambiguity_comparison"] = "per-K P1 gamma shared by P1 and P2; per-K P2 psi"
    (output / "run_info.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Results saved in {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
