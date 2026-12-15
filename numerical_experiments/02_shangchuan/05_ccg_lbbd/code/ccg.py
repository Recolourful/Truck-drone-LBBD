"""Scenario-generation CCG for the unified allow-cancel P1-DRO model."""

from __future__ import annotations

import math
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from allow_drop_lbbd import common, strengthened
from allow_drop_lbbd.risk import risk_epigraph


def _add_scenario_block(model, data, z, q, scenario, flight_u, flight_v, flight_e):
    centers = len(data["centers"])
    customers = len(data["customers"])
    recourse = gp.LinExpr()
    for center in range(centers):
        # Preserve the complete customer node set used by the shared
        # monolithic/LBBD scheduling builder. Its clique construction depends
        # on this universe, including customers whose first-stage assignment
        # is fixed to zero by the service-radius constraints.
        cost, _, _ = common.center(
            model, data, center, range(customers), flight_u, flight_v, flight_e,
            {j: z[center, j] for j in range(customers)}, True,
            f"ccg_w{scenario}_i{center}",
        )
        recourse += cost
    model.addConstr(q[scenario] >= recourse, name=f"scenario_cost_{scenario}")


def worst_case_distribution(costs, nominal, settings, method="p1"):
    """Return the exact finite-support mean-CVaR value and a maximizing distribution."""
    costs = np.asarray(costs, dtype=float)
    nominal = np.asarray(nominal, dtype=float)
    best_value = float("inf")
    best_probability = None
    thresholds = sorted(set([0.0, *costs.tolist()]))
    for eta in thresholds:
        loss = ((1 - settings["rho"]) * costs
                + settings["rho"] / (1 - settings["epsilon"]) * np.maximum(costs - eta, 0))
        with gp.Model("ccg_adversary") as adversary:
            adversary.Params.OutputFlag = 0
            probability = adversary.addVars(len(costs), lb=0, name="p")
            deviation = adversary.addVars(len(costs), lb=0, name="d")
            adversary.addConstr(gp.quicksum(probability[w] for w in range(len(costs))) == 1)
            adversary.addConstrs(deviation[w] >= probability[w] - float(nominal[w])
                                 for w in range(len(costs)))
            adversary.addConstrs(deviation[w] >= float(nominal[w]) - probability[w]
                                 for w in range(len(costs)))
            adversary.addConstr(gp.quicksum(deviation[w] for w in range(len(costs)))
                                <= settings["gamma"])
            if method == "p2":
                adversary.addConstrs(
                    probability[w] <= float(nominal[w]) + settings["psi"]
                    for w in range(len(costs)))
                adversary.addConstrs(
                    probability[w] >= max(0., float(nominal[w]) - settings["psi"])
                    for w in range(len(costs)))
            adversary.setObjective(
                gp.quicksum(float(loss[w]) * probability[w] for w in range(len(costs))),
                GRB.MAXIMIZE,
            )
            adversary.optimize()
            if adversary.Status != GRB.OPTIMAL:
                raise RuntimeError(f"Adversarial LP did not solve optimally: {adversary.Status}")
            value = settings["rho"] * eta + float(adversary.ObjVal)
            if value < best_value - 1e-9:
                best_value = value
                best_probability = np.array([probability[w].X for w in range(len(costs))])
    if best_probability is None:
        raise RuntimeError("No worst-case distribution was returned.")
    return best_value, best_probability


def _evaluate_policy(data, policy, flight_u, flight_v, flight_e, started, limit, seed):
    scenarios, centers = flight_e.shape[0], flight_e.shape[1]
    assigned = [
        [j for j, value in enumerate(policy["z"][i]) if value]
        for i in range(centers)
    ]
    pending = sum(bool(jobs) for jobs in assigned) * scenarios
    costs_upper = np.zeros(scenarios)
    costs_lower = np.zeros(scenarios)
    all_optimal = True
    results = []
    for scenario in range(scenarios):
        scenario_records = []
        for center, jobs in enumerate(assigned):
            if not jobs:
                continue
            remaining = max(0., limit - (time.perf_counter() - started))
            allocation = min(60., remaining / max(1, pending))
            result = strengthened.schedule(
                data, center, jobs, flight_u[scenario], flight_v[scenario],
                flight_e[scenario], limit=allocation, seed=seed,
            )
            pending -= 1
            costs_upper[scenario] += result["upper"]
            costs_lower[scenario] += result["lower"]
            all_optimal &= result["status"] == GRB.OPTIMAL
            scenario_records.append(dict(center=center, **result))
        results.append(dict(
            scenario=scenario, upper=float(costs_upper[scenario]),
            lower=float(costs_lower[scenario]),
            optimal=all(row["status"] == GRB.OPTIMAL for row in scenario_records),
            centers=scenario_records,
        ))
    return dict(upper=costs_upper, lower=costs_lower,
                all_optimal=all_optimal, scenarios=results)


def solve(data, method, settings, limit=3600., seed=0, log_dir=None,
          tolerance=1e-6, support_tolerance=1e-9, master_cap=900.):
    """Solve P1-DRO by adding scenario blocks from the adversarial distribution."""
    if method not in ("p1", "p2"):
        raise ValueError("Scenario-generation CCG supports P1 or P2.")
    started = time.perf_counter()
    flight_u, flight_v, flight_e = common.flights(data)
    scenarios = len(data["probabilities"])
    initial = int(np.argmax(data["probabilities"]))
    active = {initial}
    lower_bound = 0.
    upper_bound = float("inf")
    best_policy = None
    history = []

    while time.perf_counter() - started < limit:
        iteration = len(history) + 1
        remaining = max(0.01, limit - (time.perf_counter() - started))
        master_limit = min(master_cap, max(0.01, remaining * 0.6))
        master_log = None
        if log_dir is not None:
            master_log = str(log_dir / f"master_iter{iteration:02d}.log")
        with common.model(f"ccg_rmp_{iteration}", seed, master_log) as master:
            y, z, first_cost = common.first_stage(master, data)
            q = master.addVars(scenarios, lb=0, name="q")
            for scenario in sorted(active):
                _add_scenario_block(
                    master, data, z, q, scenario,
                    flight_u[scenario], flight_v[scenario], flight_e[scenario],
                )
            # Carry the best feasible CCG policy into the expanded RMP.  This
            # preserves an upper-bounded incumbent when new scenario blocks
            # are added, while leaving all first-stage variables free.
            if best_policy is not None:
                for (center, truck), variable in y.items():
                    variable.Start = best_policy["y"][center][truck]
                for (center, customer), variable in z.items():
                    variable.Start = best_policy["z"][center][customer]
            master.setObjective(
                first_cost + risk_epigraph(
                    master, q, data["probabilities"], data["winds"], method, **settings,
                ),
                GRB.MINIMIZE,
            )
            master.Params.TimeLimit = master_limit
            master.optimize()
            master_status = int(master.Status)
            master_bound = float(master.ObjBound) if math.isfinite(master.ObjBound) else 0.
            master_objective = float(master.ObjVal) if master.SolCount else None
            policy = common.read_policy(y, z, data) if master.SolCount else None
            master_q = [float(q[scenario].X) for scenario in range(scenarios)] if master.SolCount else None

        lower_bound = max(lower_bound, master_bound)
        if best_policy is not None and lower_bound > upper_bound + 1e-5:
            raise RuntimeError(
                f"CCG global lower bound exceeds its feasible upper bound: "
                f"{lower_bound}>{upper_bound}"
            )
        if policy is None:
            history.append(dict(
                iteration=iteration, active_scenarios=sorted(active),
                master_status=master_status, master_bound=master_bound,
                master_objective=None, separation=None,
            ))
            break

        evaluation = _evaluate_policy(
            data, policy, flight_u, flight_v, flight_e, started, limit, seed,
        )
        candidate = common.policy_value(data, policy) + common.risk_value(
            evaluation["upper"], data, method, settings,
        )
        if candidate < upper_bound:
            upper_bound = candidate
            best_policy = policy
        if lower_bound > upper_bound + 1e-5:
            raise RuntimeError(f"CCG lower bound exceeds its feasible upper bound: {lower_bound}>{upper_bound}")

        _, adversarial_probability = worst_case_distribution(
            evaluation["upper"], data["probabilities"], settings, method,
        )
        missing = sorted(
            scenario for scenario, probability in enumerate(adversarial_probability)
            if probability > support_tolerance and scenario not in active
        )
        relative_gap = max(0., upper_bound - lower_bound) / max(1., abs(upper_bound))
        history.append(dict(
            iteration=iteration, active_scenarios=sorted(active),
            master_status=master_status, master_bound=master_bound,
            master_objective=master_objective, rmp_q=master_q,
            candidate_upper=candidate,
            best_upper=upper_bound, lower_bound=lower_bound,
            upper_bound_from_policy=upper_bound,
            relative_gap=relative_gap,
            recourse_all_optimal=evaluation["all_optimal"],
            recourse_upper=evaluation["upper"].tolist(),
            recourse_lower=evaluation["lower"].tolist(),
            adversarial_probability=adversarial_probability.tolist(),
            scenarios_added=missing,
        ))

        if upper_bound - lower_bound <= tolerance:
            break
        if not missing:
            break
        active.update(missing)

    if best_policy is None:
        return dict(
            status=int(GRB.TIME_LIMIT), objective=None, bound=lower_bound, gap=None,
            runtime=time.perf_counter() - started, policy=None,
            iterations=len(history), generated_scenarios=sorted(active),
            convergence=history,
        )
    gap = max(0., upper_bound - lower_bound) / max(1., abs(upper_bound))
    optimal = upper_bound - lower_bound <= tolerance
    return dict(
        status=int(GRB.OPTIMAL if optimal else GRB.TIME_LIMIT),
        objective=upper_bound, bound=min(lower_bound, upper_bound), gap=gap,
        runtime=time.perf_counter() - started, policy=best_policy,
        iterations=len(history), generated_scenarios=sorted(active),
        scenario_blocks=len(active),
        converged=optimal, convergence=history,
    )
