"""Report saved P1 scenario costs and compute risk-neutral EVPI and VSS."""

import argparse
import csv
import getpass
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "code" / "shared"))

import numpy as np
from gurobipy import GRB
from run_solver import (
    PARAMETER_FILE, common, instance_catalog, json_safe, make_solver_data, sha256,
    strengthened,
)

MAIN_RUN = ROOT / "results" / "run_20261210_223642"
SETTINGS = dict(rho=0.0, epsilon=0.9, gamma=0.0, psi=0.0, radius=0.0)
FLIGHT_KEYS = ("flight_u", "flight_v", "flight_E")


def read_json(path):
    return json.loads(path.read_bytes())


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def singleton(data, wind, matrices=None):
    result = dict(data, winds=np.asarray([wind]), probabilities=np.array([1.0]))
    if matrices is None:
        matrices = common.flights(data, result["winds"])
    result.update(zip(FLIGHT_KEYS, matrices))
    return result


def interval(lo, hi):
    return dict(lower=max(0.0, lo), upper=max(0.0, hi))


def stochastic_values(data, limit, seed, output, case, previous=None):
    def solve(problem, name, saved=None, known_wind=False):
        if saved is not None and saved["status"] == GRB.OPTIMAL:
            return saved
        suffix = "_unlimited" if limit == float("inf") else ""
        return strengthened.solve(
            problem, "nominal", SETTINGS, limit=limit, seed=seed,
            log=str(output / f"{case}_{name}{suffix}.log"),
            initial=saved, known_wind=known_wind and previous is not None,
        )

    saved = previous or {}
    winds, probability = data["winds"], data["probabilities"]
    rp = solve(data, "rp", saved.get("rp"))
    ws = [
        solve(singleton(data, wind, [data[key][k:k + 1] for key in FLIGHT_KEYS]),
              f"ws{k + 1}", saved["ws"][k] if previous else None, known_wind=True)
        for k, wind in enumerate(winds)
    ]
    mean_wind = probability @ winds
    ev = solve(singleton(data, mean_wind), "ev", saved.get("ev"))
    evaluation = saved.get("evaluation") if ev is saved.get("ev") else None
    if evaluation is None or not evaluation["all_optimal"]:
        evaluation = strengthened.evaluate(data, ev["policy"], winds, limit=limit, seed=seed)
    ws_lower = probability @ [r["bound"] for r in ws]
    ws_upper = probability @ [r["objective"] for r in ws]
    eev_lower = probability @ [r["lower"] for r in evaluation["records"]]
    eev_upper = probability @ [r["upper"] for r in evaluation["records"]]
    evpi = interval(rp["bound"] - ws_upper, rp["objective"] - ws_lower)
    if ws_lower - rp["objective"] > 1e-6 or rp["bound"] - eev_upper > 1e-6:
        raise RuntimeError(f"{case}: inconsistent WS/RP/EEV bounds")
    vss = interval(eev_lower - rp["objective"], eev_upper - rp["bound"])
    evpi_certified = rp["status"] == GRB.OPTIMAL and all(r["status"] == GRB.OPTIMAL for r in ws)
    vss_certified = (rp["status"] == ev["status"] == GRB.OPTIMAL and evaluation["all_optimal"])
    summary = dict(
        instance=case, rp=rp["objective"], rp_bound=rp["bound"], rp_status=rp["status"],
        ws_upper=ws_upper, ws_lower=ws_lower,
        ws_optimal_count=sum(r["status"] == GRB.OPTIMAL for r in ws),
        ev_objective=ev["objective"], ev_bound=ev["bound"], ev_status=ev["status"],
        eev_upper=eev_upper, eev_lower=eev_lower, eev_optimal=evaluation["all_optimal"],
        evpi=max(0.0, rp["objective"] - ws_upper) if evpi_certified else None,
        evpi_lower=evpi["lower"], evpi_upper=evpi["upper"],
        vss=max(0.0, eev_upper - rp["objective"]) if vss_certified else None,
        vss_policy_lower=vss["lower"], vss_policy_upper=vss["upper"],
        evpi_certified=evpi_certified, vss_certified=vss_certified,
    )
    return dict(summary=summary, mean_wind=mean_wind, rp=rp, ws=ws, ev=ev, evaluation=evaluation)


def main(experiment_root=ROOT.parent):
    parameter_file = experiment_root / "code/shared/experiment_parameters.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", help="defaults to all 50 instances")
    parser.add_argument("--q-only", action="store_true", help="extract saved costs without a solver session")
    parser.add_argument("--limit", type=float, default=300.0, help="seconds per solve or EEV evaluation")
    parser.add_argument("--resume", action="store_true", help="reuse completed subproblems from a full previous run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--main-run", type=Path,
                        default=MAIN_RUN if experiment_root == ROOT.parent else None)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if args.resume and (args.case or args.q_only):
        parser.error("--resume requires the full instance set")
    if args.main_run is None:
        parser.error("--main-run is required")
    if not args.q_only and getpass.getuser() != "32663":
        parser.error("Run Gurobi experiments in the licensed Windows user session 32663.")
    run = read_json(args.main_run / "run_info.json")
    k = run.get("scenario_count", 8)
    rho, epsilon = run.get("rho", 0.7), run.get("epsilon", 0.9)
    output = args.output or experiment_root / f"03_main_experiment/results/wind_value_k{k}"
    output.mkdir(parents=True, exist_ok=True)
    if sha256(parameter_file) != run["parameter_table_sha256"]:
        raise ValueError("Current operation settings differ from the main experiment.")
    operations = read_json(parameter_file)["operations"]
    catalog = instance_catalog(experiment_root / "data/instances")
    cases = sorted(case for case, count in catalog if count == k) if args.case is None else sorted(set(args.case))
    ranges, scenarios, economic = [], [], []
    for case in cases:
        raw_path, matrix_path = catalog[case, k]
        name = f"{case}_K{k}_p1_lbbd_rho{rho:g}_eps{epsilon:g}".replace(".", "p")
        record = read_json(args.main_run / f"{name}.json")
        if (sha256(raw_path) != record["input_sha256"]
                or sha256(matrix_path) != record["flight_matrix_sha256"]):
            raise ValueError(f"{case}: inputs differ from the main experiment.")
        raw = read_json(raw_path)
        result = record["solver_result"]
        q = np.asarray(result["q"], dtype=float)
        objective = result["objective"]
        if len(q) != k or objective <= 0 or record["status_label"] != "optimal":
            raise ValueError(f"{case}: invalid saved P1 result.")
        ratios = 100 * q / objective
        ranges.append(dict(
            instance=case, p1_objective=objective,
            min_q2=q.min(), max_q2=q.max(), min_scenario=int(q.argmin()) + 1,
            max_scenario=int(q.argmax()) + 1, min_q2_pct=ratios.min(),
            max_q2_pct=ratios.max(), spread_pct=ratios.max() - ratios.min(),
        ))
        for index, (cost, ratio) in enumerate(zip(q, ratios)):
            scenarios.append(dict(
                instance=case, scenario=index + 1, probability=raw["nominal_probabilities"][index],
                wind_east_ms=raw["wind_east_ms"][index], wind_north_ms=raw["wind_north_ms"][index],
                q2=cost, p1_objective=objective, q2_pct=ratio,
            ))
    if not args.resume:
        write_table(output / "q2_range.csv", ranges)
        write_table(output / "q2_by_scenario.csv", scenarios)
    if args.q_only:
        return

    if args.resume:
        previous = {
            case: read_json(output / f"{case}_stochastic_values.json")
            for case in cases
        }
        economic = {case: entry["summary"] for case, entry in previous.items()}
    else:
        previous, economic = {}, {}
    for case in cases:
        saved = previous.get(case)
        if saved and saved["summary"]["evpi_certified"] and saved["summary"]["vss_certified"]:
            continue
        raw_path, matrix_path = catalog[case, k]
        with np.load(matrix_path) as matrices:
            data = make_solver_data(read_json(raw_path), matrices, operations)
        u, v, e = common.flights(data, data["winds"])
        if not (np.array_equal(e, data["flight_E"]) and np.allclose(u, data["flight_u"])
                and np.allclose(v, data["flight_v"])):
            raise ValueError(f"{case}: fixed-policy evaluator does not match the training flight rules.")
        print(f"Solving {case}", flush=True)
        record = stochastic_values(data, args.limit, 0, output, case, saved)
        destination = output / f"{case}_stochastic_values.json"
        destination.write_text(json.dumps(json_safe(record), indent=2, allow_nan=False), encoding="utf-8")
        economic[case] = record["summary"]
        write_table(output / "evpi_vss.csv", [economic[key] for key in sorted(economic)])
        certified = sum(row["evpi_certified"] and row["vss_certified"] for row in economic.values())
        print(f"{len(economic)}/{len(cases)} {case}; {certified} certified", flush=True)


if __name__ == "__main__":
    main()
