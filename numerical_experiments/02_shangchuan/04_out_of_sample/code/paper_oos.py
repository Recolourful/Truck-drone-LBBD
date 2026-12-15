"""Standalone SP, RO and P1-DRO out-of-sample comparison.

Shared data and solver helpers are kept in this file so the experiment
can be run without a second local Python module.
"""

"""Prepare weather, select parameters, and evaluate frozen K=8 policies."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import getpass
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "code" / "shared"
DATA = ROOT.parent / "data"
SCENARIOS = DATA / "processed" / "scenarios"
SEED = 20261211
ALPHA = 0.10
COSTS = ("truck", "drone", "early", "late", "unassigned", "cancellation")


def reported_total_cost(row):
    components = [float(row[name]) for name in COSTS]
    cancellation_index = COSTS.index("cancellation")
    cancellation = components[cancellation_index]
    if cancellation < -1e-8:
        raise ValueError(f"Negative cancellation cost exceeds numerical tolerance: {cancellation}")
    components[cancellation_index] = max(0.0, cancellation)
    return sum(components)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_weather(source):
    rows = []
    for line in source.read_text(encoding="ascii").splitlines():
        fields = line.split()
        direction, speed_tenths = map(int, fields[7:9])
        if -9999 in (direction, speed_tenths):
            continue
        stamp = datetime(*map(int, fields[:4]))
        speed = speed_tenths / 10
        angle = math.radians(direction)
        direction_key = direction % 360 if speed else 0
        rows.append(dict(timestamp_utc=stamp.isoformat(), date=stamp.date().isoformat(),
                         month=stamp.month, direction_deg=direction, speed_ms=speed,
                         wind_key=f"{direction_key}_{speed_tenths}",
                         east_ms=-speed * math.sin(angle) if speed else 0.,
                         north_ms=-speed * math.cos(angle) if speed else 0.))
    rows.sort(key=lambda row: row["timestamp_utc"])
    if len({row["timestamp_utc"] for row in rows}) != len(rows):
        raise ValueError("Duplicate weather timestamps")
    return rows


def weather():
    rows = read_weather(DATA / "source/weather/596730-99999-2022")
    full = [row for row in rows if row["month"] <= 6]
    test = [dict(row, weight=1.) for row in rows if row["month"] > 6]
    rng = random.Random(SEED)
    weights = {}
    for month in range(1, 7):
        dates = sorted({row["date"] for row in full if row["month"] == month})
        weights.update({day: len(dates) / 6 for day in rng.sample(dates, 6)})
    validation = [dict(row, weight=weights[row["date"]]) for row in full if row["date"] in weights]
    return validation, [dict(row, weight=1.) for row in full], test


def day_blocks(dates, size, draws):
    days = np.unique(dates)
    if len(days) < size:
        raise ValueError("Not enough dates for the requested block size")
    days_dt = np.asarray(days, dtype="datetime64[D]")
    span = days_dt[size - 1:] - days_dt[:len(days) - size + 1]
    starts = np.flatnonzero(span == np.timedelta64(size - 1, "D"))
    if not len(starts):
        raise ValueError("No contiguous calendar blocks")
    rng = np.random.default_rng(SEED)
    first = rng.choice(starts, size=(draws, math.ceil(len(days) / size)))
    blocks = (first[:, :, None] + np.arange(size)).reshape(draws, -1)[:, :len(days)]
    return np.asarray([np.bincount(row, minlength=len(days)) for row in blocks])


def radius_scale():
    assignments = read_csv(SCENARIOS / "cluster_assignments.csv")
    centers = read_csv(SCENARIOS / "K8_scenarios.csv")
    points = np.array([[float(row["wind_x_east_ms"]), float(row["wind_y_north_ms"])]
                       for row in centers])
    nominal = np.array([float(row["nominal_probability"]) for row in centers])
    dates = np.array([row["timestamp_utc"][:10] for row in assignments])
    labels = np.array([int(row["K8"]) - 1 for row in assignments])
    _, indices = np.unique(dates, return_inverse=True)
    counts = np.zeros((indices.max() + 1, 8))
    np.add.at(counts, (indices, labels), 1)
    if not np.allclose(counts.sum(axis=0) / len(labels), nominal):
        raise ValueError("Training labels and nominal frequencies disagree")
    totals = day_blocks(dates, 7, 2000) @ counts
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1).ravel()
    rows = np.repeat(np.eye(8), 8, axis=1)
    cols = np.tile(np.eye(8), (1, 8))
    transport = np.vstack((rows, cols[:-1]))
    values = []
    for counts_per_draw in totals:
        frequency = counts_per_draw / counts_per_draw.sum()
        fit = linprog(distances, A_eq=transport, b_eq=np.r_[nominal, frequency[:-1]],
                      method="highs")
        if not fit.success:
            raise RuntimeError(fit.message)
        values.append(fit.fun)
    return float(np.quantile(values, .95))


def tail(cost, weight):
    order = np.argsort(cost)[::-1]
    cost, weight = np.asarray(cost)[order], np.asarray(weight)[..., order]
    weight = weight / weight.sum(axis=-1, keepdims=True)
    mass = np.minimum(weight, np.maximum(0, ALPHA - (weight.cumsum(axis=-1) - weight)))
    return (mass @ cost) / ALPHA


def aggregate_metrics(rows):
    weight = np.array([float(row["weight"]) for row in rows])
    upper = np.array([reported_total_cost(row) for row in rows])
    lower = np.array([float(row["lower"]) for row in rows])
    return dict(
        mean_cost=float(np.average(upper, weights=weight)),
        mean_cost_lower=float(np.average(lower, weights=weight)),
        cvar90=float(tail(upper, weight)),
        cvar90_lower=float(tail(lower, weight)),
        unserved_rate=float(np.average([float(row["unserved_rate"]) for row in rows], weights=weight)),
        cancellation_rate=float(np.average([float(row["cancellation_rate"]) for row in rows], weights=weight)),
        optimal_fraction=sum(str(row["optimal"]).lower() == "true" for row in rows) / len(rows),
    )


def settings(method, rho, epsilon, radius=0., gamma=0., psi=0.):
    return dict(method=method, rho=rho, epsilon=epsilon, gamma=gamma, psi=psi, radius=radius)


def solver_api():
    sys.path.insert(0, str(SHARED))
    import run_solver
    return run_solver


def problem(api, catalog, case, operations, k=8):
    raw, matrix = catalog[case, k]
    with np.load(matrix) as tensors:
        data = api.make_solver_data(read_json(raw), tensors, operations)
    for key, value in zip(("flight_u", "flight_v", "flight_E"), api.common.flights(data, data["winds"])):
        compare = np.array_equal if key == "flight_E" else np.allclose
        if not compare(data[key], value):
            raise ValueError(f"{case}: training and replay flight rules disagree for {key}")
    return data


def train(api, data, output, case, config, seconds):
    identity = json.dumps([config, seconds], sort_keys=True)
    key = hashlib.sha256(identity.encode()).hexdigest()[:16]
    path = output / f"{case}_{key}.json"
    if path.exists():
        saved = read_json(path)
        if saved["config"] != config or saved["seconds"] != seconds:
            raise ValueError(f"Policy cache mismatch: {path}")
        return saved["result"]
    method = config["method"]
    kwargs = {key: value for key, value in config.items() if key != "method"}
    result = api.strengthened.solve(data, method, kwargs, limit=seconds,
                                    log=str(path.with_suffix(".log")))
    write_json(path, api.json_safe(dict(config=config, seconds=seconds, result=result)))
    return result


def replay_wind(api, data, policy, observation, seconds):
    wind = [[observation["east_ms"], observation["north_ms"]]]
    outbound, returned, feasible = (x[0] for x in api.common.flights(data, wind))
    assignment = np.asarray(policy["z"], dtype=bool)
    counts = assignment.sum(axis=0)
    cost = dict.fromkeys(COSTS, 0.)
    cost["truck"] = float(np.asarray(policy["y"]).sum(axis=1) @
                          (data["truck_fixed"] + data["truck_per_min"] * data["truck_minutes"]))
    cost["unassigned"] = float((counts == 0) @ data["unassigned"])
    recourse_lower, served, optimal = 0., 0, True
    for center, assigned in enumerate(assignment):
        jobs = np.flatnonzero(assigned).tolist()
        if not jobs:
            continue
        cancel_all = float(sum(data["cancellation"][job] for job in jobs))
        with api.common.model("oos_fixed_schedule") as model:
            objective, execute, parts = api.common.center(
                model, data, center, jobs, outbound, returned, feasible,
                dict.fromkeys(jobs, 1), True, "fixed",
            )
            model.setObjective(objective)
            for var in execute.values():
                var.Start = 0
            model.Params.TimeLimit = seconds
            model.optimize()
            optimal &= model.Status == 2
            recourse_lower += max(0., min(cancel_all, model.ObjBound))
            if model.SolCount and model.ObjVal <= cancel_all + 1e-7:
                cost["drone"] += float(parts[0].getValue())
                cancellation_cost = float(parts[2].getValue())
                if cancellation_cost < -1e-8:
                    raise ValueError(f"Negative cancellation cost exceeds numerical tolerance: {cancellation_cost}")
                cost["cancellation"] += max(0.0, cancellation_cost)
                for category in ("early", "late"):
                    cost[category] += sum(float(data[category][job]) *
                                          model.getVarByName(f"fixed_{category}[{job}]").X
                                          for job in jobs)
                served += sum(execute[job].X > .5 for job in jobs)
            else:
                cost["cancellation"] += cancel_all
    committed = int(assignment.sum())
    return dict(**cost, lower=cost["truck"] + cost["unassigned"] + recourse_lower,
                upper=sum(cost.values()), committed=committed, served=served,
                cancelled=committed - served, optimal=bool(optimal),
                unserved_rate=(len(counts) - served) / len(counts),
                cancellation_rate=(committed - served) / committed if committed else 0.)


def evaluate(api, data, policy, observations, seconds, caches):
    key = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    cache = caches.setdefault(key, {})
    rows = []
    for observation in observations:
        wind_key = observation["wind_key"]
        if wind_key not in cache:
            cache[wind_key] = replay_wind(api, data, policy, observation, seconds)
        rows.append(dict(**observation, **cache[wind_key]))
    return rows


def select(scores, candidates, split):
    rows = [row for row in scores if row["split"] == split]
    best = min(row["cvar90"] for row in rows)
    ranked = [row for row in rows if row["cvar90"] <= 1.001 * best]
    def order(row):
        candidate = candidates[row["candidate"]]
        return (row["unserved_rate"], row["mean_cost"], candidate["rho"],
                candidate["epsilon"], candidate["gamma"], candidate["radius"])
    return candidates[min(ranked, key=order)["candidate"]]


def validate(api, catalog, operations, args, observations, config):
    cases = sorted(case for case, k in catalog if k == 8 and case.endswith("3"))
    groups = {"full": observations, "jan_mar": [r for r in observations if r["month"] <= 3],
              "apr_jun": [r for r in observations if r["month"] > 3]}
    data = {case: problem(api, catalog, case, operations) for case in cases}
    chosen = {}
    diagnostics = []
    detail = []

    def stage(label, candidates):
        scores = []
        for i, candidate in enumerate(candidates):
            for case in cases:
                trained = train(api, data[case], args.output / "policies", case, candidate, args.train_limit)
                # Cache within one policy so large validation grids have bounded memory.
                results = evaluate(api, data[case], trained["policy"], observations,
                                   args.recourse_limit, {})
                by_time = {row["timestamp_utc"]: row for row in results}
                for split, group in groups.items():
                    score = aggregate_metrics([by_time[r["timestamp_utc"]] for r in group])
                    detail.append(dict(stage=label, candidate=i, instance=case, split=split,
                                       **candidate, train_status=trained["status"],
                                       train_gap=trained["gap"], **score))
            for split in groups:
                rows = [row for row in detail if row["stage"] == label and
                        row["candidate"] == i and row["split"] == split]
                scores.append(dict(stage=label, candidate=i, split=split, **candidate,
                                   **{m: sum(row[m] for row in rows) / len(rows)
                                      for m in aggregate_metrics(results)}))
            write_csv(args.output / "validation_instance_scores.csv", detail)
            print(f"{label}: completed candidate {i+1}/{len(candidates)}", flush=True)
        diagnostics.extend(scores)
        for split in groups:
            chosen.setdefault(split, {})[label] = select(scores, candidates, split)
        return chosen["full"][label]

    risk = stage("ra_sp", [settings("nominal", rho, epsilon)
                           for rho in (.1, .3, .5, .7, .9)
                           for epsilon in (.7, .8, .9, .95)])
    rho, epsilon = risk["rho"], risk["epsilon"]
    radii = config["calibration"]["radii_by_K"]["8"]
    stage("p1", [settings("p1", rho, epsilon, gamma=radii["p1"]["gamma"] * scale)
                 for scale in (.5, 1., 1.5)])
    scale_w = read_json(args.output / "wasserstein_calibration.json")["scale_ms"]
    stage("w_dro", [settings("wasserstein", rho, epsilon, radius=scale_w * scale)
                    for scale in (.5, 1., 1.5)])
    models = dict(chosen["full"], sp=settings("nominal", 0., epsilon),
                  ro=settings("ro", rho, epsilon))
    if args.include_p2:
        models["p2"] = settings("p2", rho, epsilon, **radii["p2"])
    write_csv(args.output / "validation_scores.csv", diagnostics)
    return dict(models=models, validation_selections=chosen, validation_cases=cases,
                wasserstein_scale=scale_w, validation_rows=len(observations))


def assess(api, catalog, operations, args, observations, models):
    for case, k in sorted(catalog):
        if k != 8:
            continue
        caches = {}
        data = problem(api, catalog, case, operations)
        for label, config in models.items():
            path = args.output / "test_detail" / f"{case}_{label}.csv"
            if path.exists():
                continue
            trained = train(api, data, args.output / "policies", case, config, args.train_limit)
            rows = evaluate(api, data, trained["policy"], observations, args.recourse_limit, caches)
            write_csv(path, [dict(instance=case, model=label, train_status=trained["status"],
                                  train_gap=trained["gap"], **row) for row in rows])
        print(f"Test completed: {case}", flush=True)


def summarize(output, observations, cases, models, scales, high_wind, draws):
    dates = np.array([row["date"] for row in observations])
    _, indices = np.unique(dates, return_inverse=True)
    scenario_weights = {size: day_blocks(dates, size, draws)[:, indices] for size in (3, 7, 14)}
    bootstrap = {size: np.zeros(draws) for size in scenario_weights}
    report, pair = [], []
    for case in cases:
        curves = {}
        scores = {}
        for label in models:
            rows = read_csv(output / "test_detail" / f"{case}_{label}.csv")
            if [row["timestamp_utc"] for row in rows] != [r["timestamp_utc"] for r in observations]:
                raise ValueError(f"Misaligned test observations: {case}/{label}")
            for subset, group in (("all", rows),
                                  ("high_wind", [r for r in rows if float(r["speed_ms"]) >= high_wind])):
                score = aggregate_metrics(group)
                report.append(dict(instance=case, scale=scales[case], model=label, subset=subset,
                                   train_status=rows[0]["train_status"], train_gap=rows[0]["train_gap"],
                                   observations=len(group), **score))
                scores[label, subset] = score
            if label in ("p1", "ra_sp"):
                curves[label] = [float(row["upper"]) for row in rows]
        for subset in ("all", "high_wind"):
            p1, ra = scores["p1", subset], scores["ra_sp", subset]
            pair.append(dict(instance=case, scale=scales[case], subset=subset,
                             **{key: p1[key] - ra[key] for key in
                                ("mean_cost", "cvar90", "unserved_rate", "cancellation_rate")},
                             cvar90_difference_lower=p1["cvar90_lower"] - ra["cvar90"],
                             cvar90_difference_upper=p1["cvar90"] - ra["cvar90_lower"]))
        for size, weight in scenario_weights.items():
            bootstrap[size] += tail(curves["p1"], weight) - tail(curves["ra_sp"], weight)
    write_csv(output / "test_instance_metrics.csv", report)
    write_csv(output / "test_p1_minus_ra_sp.csv", pair)
    pooled = []
    for scale in ("all", *sorted(set(scales.values()))):
        for label in models:
            for subset in ("all", "high_wind"):
                items = [r for r in report if r["model"] == label and r["subset"] == subset
                         and (scale == "all" or r["scale"] == scale)]
                pooled.append(dict(scale=scale, model=label, subset=subset, instances=len(items),
                                   **{m: sum(row[m] for row in items) / len(items) for m in
                                      ("mean_cost", "mean_cost_lower", "cvar90", "cvar90_lower",
                                       "unserved_rate", "cancellation_rate", "optimal_fraction")}))
    write_csv(output / "test_summary.csv", pooled)
    primary = [row for row in pair if row["subset"] == "all"]
    intervals = []
    for size, values in bootstrap.items():
        lo, hi = np.quantile(values / len(cases), [.025, .975])
        intervals.append(dict(block_days=size, draws=draws, cvar90_difference=
                              sum(row["cvar90"] for row in primary) / len(primary),
                              ci_lower=lo, ci_upper=hi, includes_zero=bool(lo <= 0 <= hi),
                              solver_lower=sum(row["cvar90_difference_lower"] for row in primary) / len(primary),
                              solver_upper=sum(row["cvar90_difference_upper"] for row in primary) / len(primary)))
    write_csv(output / "test_paired_intervals.csv", intervals)

"""Run the original paper's SP, RO and P1-DRO comparison on Shangchuan K=8."""

import argparse
from pathlib import Path
import random
import shutil
from statistics import mean, median
import time

import numpy as np



def strata(test, sampled=False):
    early = [row for row in test if row["month"] in (7, 8)]
    late = [row for row in test if row["month"] in (9, 10)]
    threshold = median(row["speed_ms"] for row in early)
    if sampled:
        pool = [row for row in early if row["speed_ms"] >= threshold]
        high = sorted(random.Random(SEED).sample(pool, 30),
                      key=lambda row: row["timestamp_utc"])
        general = [late[i * (len(late) - 1) // 29] for i in range(30)]
        return {"all": high + general, "high_pressure": high, "general": general}, threshold
    return {
        "all": test,
        "high_pressure": [row for row in early if row["speed_ms"] >= threshold],
        "general": late[::5],
    }, threshold


def instance_metrics(rows):
    score = aggregate_metrics(rows)
    committed = int(rows[0]["committed"])
    fsu = int(rows[0]["fsu"])
    return dict(
        mean_cost=score["mean_cost"], cvar90=score["cvar90"],
        max_cost=max(reported_total_cost(row) for row in rows),
        fsu=fsu, ssc_pct=100 * score["cancellation_rate"] if committed else None,
        tud_pct=100 * score["unserved_rate"],
        mean_cost_lower=score["mean_cost_lower"], cvar90_lower=score["cvar90_lower"],
        max_cost_lower=max(float(row["lower"]) for row in rows),
        optimal_fraction=score["optimal_fraction"],
    )


def report(output, cases, samples):
    detail = []
    for case, scale in cases.items():
        for label in ("SP", "RO", "P1-DRO"):
            path = output / "test_detail" / f"{case}_{label}.csv"
            rows = read_csv(path)
            by_time = {row["timestamp_utc"]: row for row in rows}
            if len(rows) != len(samples["all"]) or set(by_time) != {
                row["timestamp_utc"] for row in samples["all"]
            }:
                raise ValueError(f"Incomplete observations: {path}")
            for name, observations in samples.items():
                selected = [by_time[row["timestamp_utc"]] for row in observations]
                detail.append(dict(instance=case, scale=scale, model=label, stratum=name,
                                   observations=len(selected), train_status=rows[0]["train_status"],
                                   train_gap=rows[0]["train_gap"], **instance_metrics(selected)))
    write_csv(output / "instance_results.csv", detail)
    summary = []
    for scale in ("all", *sorted(set(cases.values()))):
        for label in ("SP", "RO", "P1-DRO"):
            for name, observations in samples.items():
                rows = [row for row in detail if row["model"] == label and row["stratum"] == name
                        and (scale == "all" or row["scale"] == scale)]
                keys = ("mean_cost", "cvar90", "max_cost", "fsu", "ssc_pct", "tud_pct",
                        "mean_cost_lower", "cvar90_lower", "max_cost_lower", "optimal_fraction")
                averages = {key: mean(v) if (v := [r[key] for r in rows if r[key] is not None])
                            else None for key in keys}
                summary.append(dict(scale=scale, model=label, stratum=name, instances=len(rows),
                                    observations=len(observations),
                                    ssc_defined_instances=sum(r["ssc_pct"] is not None for r in rows),
                                    **averages))
    write_csv(output / "paper_summary.csv", summary)


def main(experiment_root=ROOT.parent, weather_source=None):
    root = experiment_root / "04_out_of_sample"
    parameter_file = experiment_root / "code/shared/experiment_parameters.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sampled", action="store_true", help="use the fixed 30+30 weather sample")
    parser.add_argument("--main-run", type=Path, default=(
        ROOT.parent / "03_main_experiment/results/run_20261210_223642"
        if experiment_root == ROOT.parent else None
    ))
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--prepare-only", action="store_true", help="write the test weather and protocol without solving")
    args = parser.parse_args()
    if args.main_run is None and not args.prepare_only:
        parser.error("--main-run is required for policy evaluation")
    if not args.prepare_only and getpass.getuser() != "32663":
        parser.error("Run Gurobi experiments in the licensed Windows user session 32663.")
    suffix = "_prepared" if args.prepare_only else ""
    suffix += "_sample60" if args.sampled else ""
    source = weather_source or DATA / "source/weather/596730-99999-2022"
    test = [dict(row, weight=1.) for row in read_weather(source)
            if row["timestamp_utc"].startswith("2022-") and row["month"] in (7, 8, 9, 10)]
    samples, threshold = strata(test, args.sampled)
    test = samples["all"]
    api = solver_api()
    params = read_json(parameter_file)
    indexed = read_json(args.main_run / "run_info.json") if not args.prepare_only else {}
    if experiment_root != ROOT.parent and args.prepare_only:
        diagnostic = experiment_root / "data/processed/diagnostics/scenario_selection.json"
        indexed["scenario_count"] = read_json(diagnostic)["K"]
    k = indexed.get("scenario_count", 8)
    prior = root / "results" / f"paper_sp_ro_dro_k{k}"
    output = args.output or prior.with_name(prior.name + suffix)
    if suffix and output.resolve() == prior.resolve():
        parser.error("Use a separate output directory for prepared or sampled data")
    rho, epsilon = indexed.get("rho", .7), indexed.get("epsilon", .9)
    models = {"SP": settings("nominal", 0., .9), "RO": settings("ro", 0., .9),
              "P1-DRO": settings("p1", rho, epsilon,
                                     gamma=params["calibration"]["radii_by_K"][str(k)]["p1"]["gamma"])}
    catalog = api.instance_catalog(experiment_root / "data/instances")
    cases = {case: paths[0].parents[2].name for (case, count), paths in sorted(catalog.items()) if count == k}
    if args.case:
        unknown = set(args.case) - cases.keys()
        if unknown:
            parser.error(f"Unknown K={k} cases: {sorted(unknown)}")
        cases = {case: scale for case, scale in cases.items() if case in args.case}
    manifest = dict(models=models, high_pressure_median_ms=threshold,
                    weather_sha256=digest(source), parameter_sha256=digest(parameter_file),
                    counts={label: len(rows) for label, rows in samples.items()},
                    cases=cases, train_limit=3600., recourse_limit=60.)
    if args.sampled:
        manifest.update(sample_seed=SEED, sample_rule="30 random high, 30 equally spaced general",
                        timestamps=[row["timestamp_utc"] for row in test])
    original = args.main_run
    if experiment_root != ROOT.parent:
        manifest["scenario_count"] = k
        if not args.prepare_only:
            manifest["main_run"] = str(original.resolve())
            manifest["main_run_sha256"] = digest(original / "run_info.json")
            manifest["input_sha256"] = {case: [digest(path) for path in catalog[case, k]] for case in cases}
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol.json").exists() and read_json(output / "protocol.json") != manifest:
        raise ValueError("Existing run uses a different protocol")
    write_json(output / "protocol.json", manifest)
    write_csv(output / "test_strata.csv", [dict(stratum=name, **r)
                  for name, observations in samples.items() for r in observations])
    if args.prepare_only:
        return
    for directory in ("policies", "test_detail"):
        (output / directory).mkdir(exist_ok=True)
    reuse = False
    if args.sampled and (prior / "protocol.json").exists():
        previous_protocol = read_json(prior / "protocol.json")
        reuse = all(previous_protocol[key] == manifest[key] for key in
                    ("models", "weather_sha256", "parameter_sha256", "cases",
                     "train_limit", "recourse_limit"))
    if reuse:
        for path in (prior / "policies").glob("*.json"):
            destination = output / "policies" / path.name
            if not destination.exists():
                shutil.copy2(path, destination)
    print(f"Strata: {manifest['counts']}", flush=True)
    for i, case in enumerate(cases, 1):
        started = time.perf_counter()
        caches = {}
        data = problem(api, catalog, case, params["operations"], k)
        for label, config in models.items():
            path = output / "test_detail" / f"{case}_{label}.csv"
            if path.exists():
                continue
            if reuse and (prior / "test_detail" / path.name).exists():
                old_rows = {row["timestamp_utc"]: row for row in
                            read_csv(prior / "test_detail" / path.name)}
                if all(row["timestamp_utc"] in old_rows for row in test):
                    write_csv(path, [old_rows[row["timestamp_utc"]] for row in test])
                    continue
            if label == "P1-DRO":
                name = f"{case}_K{k}_p1_lbbd_rho{rho:g}_eps{epsilon:g}".replace(".", "p")
                previous = read_json(original / f"{name}.json")
                raw, matrix = catalog[case, k]
                if (indexed["parameter_table_sha256"] != manifest["parameter_sha256"]
                        or previous["input_sha256"] != digest(raw)
                        or previous["flight_matrix_sha256"] != digest(matrix)
                        or previous["risk_parameters"] != {k: v for k, v in config.items() if k != "method"}):
                    raise ValueError(f"{case}: original P1 inputs or parameters differ")
                trained = previous["solver_result"]
                write_json(output / "policies" / f"{case}_P1-DRO.json",
                               dict(source=str(original), config=config, result=trained))
            else:
                trained = train(api, data, output / "policies", case, config, manifest["train_limit"])
            rows = evaluate(api, data, trained["policy"], test, manifest["recourse_limit"], caches)
            fsu = len(data["customers"]) - int(np.asarray(trained["policy"]["z"]).sum())
            write_csv(path, [dict(instance=case, model=label, fsu=fsu,
                                      train_status=trained["status"], train_gap=trained["gap"], **r)
                                 for r in rows])
        print(f"{i}/{len(cases)} {case} ({time.perf_counter()-started:.1f}s)", flush=True)
    report(output, cases, samples)
    print(output / "paper_summary.csv", flush=True)


if __name__ == "__main__":
    main()
