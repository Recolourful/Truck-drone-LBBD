"""Reconstruct worst-case probabilities and summarize matched norm-ball runs."""
import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.optimize import linprog


TOLERANCE = 1e-6


def worst_distribution(q, p0, rho, epsilon, gamma, psi=None):
    """Maximize mean-CVaR using scenario probabilities and CVaR tail weights."""
    k = len(q)
    eye = np.eye(k)
    zeros = np.zeros_like(eye)
    z = np.zeros(k)
    ones = np.ones(k)
    upper = np.block([
        [eye, zeros, -eye],
        [-eye, zeros, -eye],
        [z, z, ones],
        [-eye, (1 - epsilon) * eye, zeros],
    ])
    equal = np.array([np.r_[ones, z, z], np.r_[z, ones, z]])
    bounds = ([(0, 1)] * k if psi is None else
              [(max(0, p - psi), min(1, p + psi)) for p in p0])
    result = linprog(
        -np.r_[(1 - rho) * q, rho * q, z],
        A_ub=upper, b_ub=np.r_[p0, -p0, gamma, z],
        A_eq=equal, b_eq=[1, 1],
        bounds=bounds + [(0, None)] * (2 * k), method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Worst-distribution LP failed: {result.message}")
    return -float(result.fun), result.x[:k]


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, root):
    from run_solver import instance_catalog, make_solver_data, common, sha256

    info = json.loads((output / "run_info.json").read_bytes())
    config = root / "code/shared/experiment_parameters.json"
    if sha256(config) != info["parameter_table_sha256"]:
        raise ValueError("Experiment parameters changed since the solve")
    operations = json.loads(config.read_bytes())["operations"]
    catalog = instance_catalog(root / "data/instances")
    pairs = defaultdict(dict)
    for name in info["records"]:
        record = json.loads((output / name).read_bytes())
        settings = record["risk_parameters"]
        key = (record["instance"], record["algorithm"], settings["rho"], settings["epsilon"])
        pairs[key][record["method"]] = record

    pair_rows = []
    scenario_rows = []
    for (instance, algorithm, rho, epsilon), pair in sorted(pairs.items()):
        p1, p2 = pair["p1"], pair["p2"]
        case, count = instance.rsplit("_K", 1)
        k = int(count)
        gamma = p1["risk_parameters"]["gamma"]
        psi = p2["risk_parameters"]["psi"]
        if gamma != p2["risk_parameters"]["gamma"] or gamma <= 0 or psi <= 0:
            raise ValueError(f"{instance}: expected positive matched radii")
        key = dict(instance=instance, K=k, algorithm=algorithm, rho=rho, epsilon=epsilon,
                   gamma=gamma, psi=psi)
        optimum = p1["status_label"] == p2["status_label"] == "optimal"
        row = dict(
            **key, p1_status=p1["status_label"], p2_status=p2["status_label"],
            both_optimal=optimum,
            p1_objective=p1.get("solver_result", {}).get("objective"),
            p2_objective=p2.get("solver_result", {}).get("objective"),
            p1_gap=p1.get("solver_result", {}).get("gap"),
            p2_gap=p2.get("solver_result", {}).get("gap"),
            p1_seconds=p1["runtime_seconds"], p2_seconds=p2["runtime_seconds"],
            p2_minus_p1_pct=None, p1_d1=None, p2_d1=None, p2_dinf=None,
            p1_max_shift=None, p2_max_shift=None, p2_inf_binding=None,
            fixed_p1_risk_reduction=None, fixed_p1_risk_reduced=None,
            switched_centers=None, reassigned_customers=None,
        )
        pair_rows.append(row)
        if not optimum:
            continue
        path, flight_path = catalog[case, k]
        if any(r["input_sha256"] != sha256(path) or
               r["flight_matrix_sha256"] != sha256(flight_path) for r in (p1, p2)):
            raise ValueError(f"{instance}: input or flight matrix changed since the solve")
        raw = json.loads(path.read_bytes())
        p0 = np.asarray(raw["nominal_probabilities"])
        with np.load(flight_path) as flight:
            data = make_solver_data(raw, flight, operations)
        s1, s2 = (r["solver_result"] for r in (p1, p2))
        q1, q2 = (np.asarray(s["q"], dtype=float) for s in (s1, s2))
        r1, w1 = worst_distribution(q1, p0, rho, epsilon, gamma)
        r2, w2 = worst_distribution(q2, p0, rho, epsilon, gamma, psi)
        restricted, _ = worst_distribution(q1, p0, rho, epsilon, gamma, psi)
        for solution, risk in ((s1, r1), (s2, r2)):
            reconstructed = common.policy_value(data, solution["policy"]) + risk
            if not np.isclose(reconstructed, solution["objective"], atol=TOLERANCE, rtol=1e-8):
                raise ValueError(f"{instance}: reconstructed objective disagrees with the solve")
        delta = s2["objective"] - s1["objective"]
        if delta > TOLERANCE or restricted > r1 + TOLERANCE:
            raise ValueError(f"{instance}: the additional constraint increased the worst-case value")
        d1, d2 = w1 - p0, w2 - p0
        max1, max2 = np.max(np.abs(d1)), np.max(np.abs(d2))
        dinf = max2 / psi
        y1, y2 = (np.asarray(s["policy"]["y"]).sum(axis=1) for s in (s1, s2))
        z1, z2 = (np.asarray(s["policy"]["z"]) for s in (s1, s2))
        row.update(
            p2_minus_p1_pct=100 * delta / s1["objective"] if s1["objective"] else None,
            p1_d1=np.sum(np.abs(d1)) / gamma, p2_d1=np.sum(np.abs(d2)) / gamma,
            p2_dinf=dinf, p1_max_shift=max1, p2_max_shift=max2,
            p2_inf_binding=abs(dinf - 1) <= TOLERANCE,
            fixed_p1_risk_reduction=r1 - restricted, fixed_p1_risk_reduced=r1 - restricted > TOLERANCE,
            switched_centers=np.count_nonzero(y1 != y2),
            reassigned_customers=np.count_nonzero(np.any(z1 != z2, axis=0)),
        )
        for index, (x, y) in enumerate(zip(raw["wind_east_ms"], raw["wind_north_ms"])):
            scenario_rows.append(dict(
                **key, scenario=index + 1, wind_east_ms=x, wind_north_ms=y,
                nominal_probability=p0[index], p1_probability=w1[index], p2_probability=w2[index],
                p1_shift=d1[index], p2_shift=d2[index], p1_q=q1[index], p2_q=q2[index],
            ))

    by_k = defaultdict(list)
    for row in pair_rows:
        by_k[row["K"], row["algorithm"], row["rho"], row["epsilon"]].append(row)
    summary = []
    for (k, algorithm, rho, epsilon), rows in sorted(by_k.items()):
        certified = [row for row in rows if row["both_optimal"]]
        averages = {}
        for field in ("p1_d1", "p2_d1", "p2_dinf", "p2_minus_p1_pct", "fixed_p1_risk_reduction"):
            values = [row[field] for row in certified if row[field] is not None]
            averages[f"mean_{field}"] = mean(values) if values else None
        summary.append(dict(
            K=k, algorithm=algorithm, rho=rho, epsilon=epsilon, gamma=rows[0]["gamma"], psi=rows[0]["psi"],
            pairs=len(rows), optimal_pairs=len(certified),
            p2_inf_binding_pairs=sum(r["p2_inf_binding"] for r in certified),
            fixed_p1_risk_reduced_pairs=sum(r["fixed_p1_risk_reduced"] for r in certified),
            **averages,
        ))
    write_csv(output / "matched_pairs.csv", pair_rows)
    write_csv(output / "matched_summary_by_k.csv", summary)
    scenario_fields = [
        "instance", "K", "algorithm", "rho", "epsilon", "gamma", "psi", "scenario",
        "wind_east_ms", "wind_north_ms", "nominal_probability", "p1_probability", "p2_probability",
        "p1_shift", "p2_shift", "p1_q", "p2_q",
    ]
    write_csv(output / "matched_scenario_probabilities.csv", scenario_rows, scenario_fields)
    print(f"Matched comparison saved in {output / 'matched_summary_by_k.csv'}", flush=True)
