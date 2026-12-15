"""Solve one known-wind WS scenario directly as a Gurobi MILP."""

import argparse
from datetime import datetime
from pathlib import Path
import time

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from wind_value import (
    ROOT, PARAMETER_FILE, common, instance_catalog, make_solver_data,
    read_json, strengthened,
)
from run_solver import json_safe
import json


def solve(data, scenario, saved, limit, log):
    if np.any(data["cancellation"] < data["unassigned"]):
        raise ValueError("This reduction requires cancellation costs >= unassigned costs.")
    u, v, eligible = (array[scenario] for array in common.flights(data))
    distance = np.linalg.norm(data["centers"][:, None] - data["customers"][None, :], axis=2)
    eligible = eligible & (distance <= data["service_radius"])
    policy = saved["policy"]
    started = time.perf_counter()
    with common.model("static_ws", log=str(log)) as model:
        y, z, first = common.first_stage(model, data)
        recourse = []
        start_assignment = {}
        for i in range(len(data["centers"])):
            jobs = np.flatnonzero(eligible[i]).tolist()
            for j in np.flatnonzero(~eligible[i]):
                z[i, j].UB = 0
            if not jobs:
                continue
            cost, execute, _ = common.center(
                model, data, i, jobs, u, v, eligible,
                {j: z[i, j] for j in jobs}, True, f"center_{i}",
            )
            model.addConstrs(execute[j] == z[i, j] for j in jobs)
            recourse.append(cost)
            scheduled = strengthened.schedule(
                data, i, [j for j in jobs if policy["z"][i][j]], u, v, eligible,
            )
            served = set(scheduled["served"])
            for j in jobs:
                start_assignment[i, j] = int(j in served)
            for j in jobs:
                execute[j].Start = start_assignment[i, j]
        objective = first + gp.quicksum(recourse)
        model.setObjective(objective)
        for (i, a), var in y.items():
            var.Start = policy["y"][i][a]
        for pair, var in z.items():
            var.Start = start_assignment.get(pair, 0)
        model.Params.TimeLimit = limit
        model.optimize()
        result = dict(
            status=int(model.Status), runtime=time.perf_counter() - started,
            solver_runtime=float(model.Runtime), bound=float(model.ObjBound),
            objective=float(model.ObjVal) if model.SolCount else None,
            gap=float(model.MIPGap) if model.SolCount else None,
            variables=model.NumVars, constraints=model.NumConstrs,
            nodes=float(model.NodeCount),
            policy=common.read_policy(y, z, data) if model.SolCount else None,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="i091")
    parser.add_argument("--scenario", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--limit", type=float, default=120)
    args = parser.parse_args()
    if not args.limit > 0:
        parser.error("--limit must be positive")
    raw, matrix = instance_catalog()[args.case, 8]
    with np.load(matrix) as arrays:
        data = make_solver_data(read_json(raw), arrays, read_json(PARAMETER_FILE)["operations"])
    original = ROOT / "results" / "wind_value_k8"
    previous = read_json(original / f"{args.case}_stochastic_values.json")
    saved = previous["ws"][args.scenario - 1]
    output = ROOT / "results" / "static_ws_trial" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    result = solve(data, args.scenario - 1, saved, args.limit, output / "gurobi.log")
    result.update(case=args.case, scenario=args.scenario, limit=args.limit,
                  previous={key: saved[key] for key in ("status", "objective", "bound", "gap", "runtime")})
    (output / "result.json").write_text(json.dumps(json_safe(result), indent=2), encoding="utf-8")
    print(output)
    print({key: value for key, value in result.items() if key != "policy"})


if __name__ == "__main__":
    main()
