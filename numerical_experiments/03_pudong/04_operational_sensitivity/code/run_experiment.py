"""Run the paired cost and service-radius sensitivity study for Pudong."""
import argparse
import csv
from datetime import datetime
import getpass
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parents[1] / "results"
MAIN_RUN = ROOT / "03_main_experiment/results/run_20261213_212351"
PARAMETERS = ROOT / "code/shared/experiment_parameters.json"
CASES = tuple(f"i{scale:02d}{slot}" for scale in (1, 3, 5, 9) for slot in (1, 2, 3))
COST_FACTORS = {
    "truck_fixed": ("truck_fixed",),
    "truck_time": ("truck_per_min",),
    "drone_time": ("drone_per_min",),
    "early": ("early",),
    "late": ("late",),
    "unserved": ("unassigned", "cancellation"),
}
LEVELS = (0.8, 1.2)
RADII = (8, 10, 12, 16, 20)
ENDURANCES = (10, 15, 20, 25, 30)

sys.path.insert(0, str(ROOT.with_name("02_shangchuan") / "code/shared"))
from run_solver import common, instance_catalog, json_safe, make_solver_data, sha256, strengthened


def load(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def metrics(data, result, baseline, limit, seed):
    """Evaluate the saved first-stage policy across the same training scenarios."""
    policy = result["policy"]
    y, z = (np.asarray(policy[key], dtype=int) for key in ("y", "z"))
    baseline_y, baseline_z = (np.asarray(baseline["policy"][key], dtype=int) for key in ("y", "z"))
    committed = z.sum(axis=0)
    probabilities = data["probabilities"]
    replay = strengthened.evaluate(data, policy, data["winds"], limit=limit, seed=seed)
    records = replay["records"]
    if replay["all_optimal"]:
        replay_costs = np.asarray([row["upper"] for row in records]) - common.policy_value(data, policy)
        if np.any(replay_costs > np.asarray(result["q"]) + 1e-5):
            raise ValueError("Replayed recourse exceeds the saved feasible scenario costs.")
    drone, window, cancellation = probabilities @ np.array([r["components"] for r in records])
    truck_fixed = data["truck_fixed"] * y.sum()
    truck_time = (y.sum(axis=1) * data["truck_per_min"]) @ data["truck_minutes"]
    unassigned = (1 - committed) @ data["unassigned"]
    cancel_count = probabilities @ [r["cancelled"] for r in records]
    coverage = probabilities @ [r["served"] / len(committed) for r in records]
    return dict(
        replay_optimal=replay["all_optimal"],
        nominal_total=truck_fixed + truck_time + drone + window + unassigned + cancellation,
        truck_fixed=truck_fixed, truck_time=truck_time, drone=drone, time_window=window,
        unassigned=unassigned, cancellation=cancellation,
        first_stage_unassigned=int(np.count_nonzero(committed == 0)),
        expected_cancelled=cancel_count,
        expected_service_rate=coverage,
        worst_service_rate=min(r["served"] for r in records) / len(committed),
        trucks=int(y.sum()),
        changed_centers=int(np.count_nonzero(y.sum(axis=1) != baseline_y.sum(axis=1))),
        changed_assignments=int(np.count_nonzero(np.any(z != baseline_z, axis=0))),
    )


def sensitivity(data, baseline, base_metrics, distance, factor, level, settings, limit, seed, log):
    varied = data.copy()
    reused = False
    if factor == "service_radius":
        varied["service_radius"] = level
        assigned = np.asarray(baseline["policy"]["z"], dtype=bool)
        reused = level <= data["service_radius"] and np.all(distance[assigned] <= level)
    elif factor == "endurance":
        varied["endurance"] = level
        # Recompute eligibility from unmasked flight times at the new budget.
        u, v, eligible = common.flights(varied, varied["winds"])
        varied.update(flight_u=u, flight_v=v, flight_E=eligible)
        assigned = np.asarray(baseline["policy"]["z"], dtype=bool)
        reused = level <= data["endurance"] and np.array_equal(
            eligible[:, assigned], data["flight_E"][:, assigned]
        )
    else:
        for key in COST_FACTORS[factor]:
            varied[key] = level * data[key]
        # Increasing a nonnegative cost that the baseline policy never incurs
        # preserves its optimum. Early/late cost is recorded jointly.
        if factor in ("early", "late") and level >= 1:
            reused = base_metrics["replay_optimal"] and base_metrics["time_window"] == 0
        if factor == "unserved" and level >= 1:
            reused = (base_metrics["replay_optimal"] and base_metrics["first_stage_unassigned"] == 0
                      and base_metrics["expected_cancelled"] == 0)

    if reused:
        return baseline, base_metrics, "baseline_certificate"
    result = strengthened.solve(varied, "p1", settings, limit=limit, seed=seed, log=log)
    values = metrics(varied, result, baseline, limit, seed)
    return result, values, "solved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--factor", nargs="+", choices=(*COST_FACTORS, "service_radius", "endurance"))
    parser.add_argument("--limit", type=float, default=300, help="seconds per LBBD solve and per policy replay")
    parser.add_argument("--run-id", help="output folder name, or a previous run ID to resume")
    args = parser.parse_args()
    if not np.isfinite(args.limit) or args.limit <= 0:
        parser.error("--limit must be a positive number")
    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    if Path(run_id).name != run_id or run_id in ("", ".", ".."):
        parser.error("--run-id must be a folder name")
    if getpass.getuser() != "32663":
        parser.error("Run Gurobi in the licensed Windows user session 32663.")

    import gurobipy as gp

    print(f"PID {os.getpid()}, user {getpass.getuser()}, {sys.executable}, Gurobi {gp.gurobi.version()}", flush=True)
    with gp.Model("operational_sensitivity_license_check"):
        pass

    info = load(MAIN_RUN / "run_info.json")
    parameter_hash = sha256(PARAMETERS)
    if parameter_hash != info["parameter_table_sha256"]:
        raise ValueError("The operating parameter file differs from the main experiment.")
    operations = load(PARAMETERS)["operations"]
    k, rho, epsilon = (info[key] for key in ("scenario_count", "rho", "epsilon"))
    catalog = instance_catalog(ROOT / "data/instances")
    cases = sorted(set(args.case))
    factors = args.factor or [*COST_FACTORS, "service_radius"]
    grids = {"service_radius": RADII, "endurance": ENDURANCES}
    levels = {factor: list(grids.get(factor, LEVELS)) for factor in dict.fromkeys(factors)}
    output = RESULTS / run_id
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        main_run=MAIN_RUN.name, main_run_sha256=sha256(MAIN_RUN / "run_info.json"),
        parameter_sha256=parameter_hash, K=k, rho=rho, epsilon=epsilon,
        cases=cases, levels=levels, limit_seconds=args.limit,
        inputs={case: [sha256(path) for path in catalog[case, k]] for case in cases},
    )
    if (output / "protocol.json").exists() and load(output / "protocol.json") != protocol:
        raise ValueError("Choose a new run ID when the sensitivity settings or inputs change.")
    save(output / "protocol.json", protocol)

    rows = []
    total = len(cases) * (1 + sum(map(len, levels.values())))
    for case in cases:
        path, flight_path = catalog[case, k]
        name = f"{case}_K{k}_p1_lbbd_rho{rho:g}_eps{epsilon:g}".replace(".", "p")
        record = load(MAIN_RUN / f"{name}.json")
        if (record["status_label"] != "optimal" or
                [record["input_sha256"], record["flight_matrix_sha256"]] != protocol["inputs"][case]):
            raise ValueError(f"{case}: no compatible optimal baseline policy.")
        settings, seed, baseline = (record[key] for key in ("risk_parameters", "seed", "solver_result"))
        with np.load(flight_path) as matrix:
            data = make_solver_data(load(path), matrix, operations)
        u, v, eligible = common.flights(data, data["winds"])
        if not (np.array_equal(eligible, data["flight_E"]) and
                np.allclose(u, data["flight_u"]) and np.allclose(v, data["flight_v"])):
            raise ValueError(f"{case}: saved and replay flight matrices disagree.")
        distance = np.linalg.norm(data["centers"][:, None, :] - data["customers"][None, :, :], axis=2)
        variations = [("baseline", 1.0)]
        variations.extend((factor, level) for factor, values in levels.items() for level in values)
        base_metrics = None
        for factor, level in variations:
            item = output / f"{case}_{factor}_{level:g}.json"
            if item.exists():
                details = load(item)
            else:
                if factor == "baseline":
                    result = baseline
                    values = metrics(data, baseline, baseline, args.limit, seed)
                    origin = "main_experiment"
                else:
                    result, values, origin = sensitivity(
                        data, baseline, base_metrics, distance, factor, level, settings,
                        args.limit, seed, item.with_suffix(".log"),
                    )
                radius = level if factor == "service_radius" else data["service_radius"]
                eligible = data["flight_E"]
                if factor == "endurance":
                    _, _, eligible = common.flights(dict(data, endurance=level), data["winds"])
                row = dict(
                    case=case, scale=path.relative_to(ROOT / "data/instances").parts[0],
                    K=k, factor=factor, level=level, radius_km=radius, origin=origin,
                    status=int(result["status"]), optimal=result["status"] == gp.GRB.OPTIMAL,
                    objective=result["objective"], bound=result["bound"], gap=result["gap"],
                    objective_change_pct=100 * (result["objective"] / baseline["objective"] - 1),
                    solve_seconds=result["runtime"] if origin == "solved" else 0.0,
                    radius_eligible_share=np.mean(distance <= radius),
                    nominal_flyable_link_share=data["probabilities"] @
                    (eligible & (distance <= radius)).mean(axis=(1, 2)),
                    **values,
                )
                if "endurance" in levels:
                    row["endurance_min"] = level if factor == "endurance" else data["endurance"]
                    row["nominal_reachable_customer_share"] = data["probabilities"] @ (
                        eligible & (distance <= radius)
                    ).any(axis=1).mean(axis=1)
                details = dict(row=row, result=result, metrics=values)
                save(item, details)
            if factor == "baseline":
                base_metrics = details["metrics"]
            row = details["row"]
            rows.append(row)
            print(f"{len(rows)}/{total} {case} {factor} {level:g} "
                  f"{row['origin']} status={row['status']} gap={row['gap']:.3%}", flush=True)
            tmp = output / "summary.tmp"
            with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(output / "summary.csv")
    print(f"Completed {len(rows)} operational sensitivity records in {output}", flush=True)


if __name__ == "__main__":
    main()
