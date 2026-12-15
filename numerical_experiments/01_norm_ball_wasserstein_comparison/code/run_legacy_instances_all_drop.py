"""Re-run the 24 legacy P1/Wasserstein instances with all-drop recourse.

The source JSON preserves the legacy synthetic layout, wind supports, scenario
probabilities, and per-case P1/Wasserstein calibration.  Only the operational
solver is changed: ``allow_drop_lbbd.strengthened`` permits a committed drone
job to be cancelled separately in each second-stage wind scenario.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "source" / "legacy_instance_inputs.json"
RESULTS_DIR = ROOT / "results"
MODEL_PACKAGE = ROOT.parents[1] / "model" / "python"
sys.path.insert(0, str(MODEL_PACKAGE))

from allow_drop_lbbd import common, strengthened  # noqa: E402


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def all_drop_data(legacy_case: dict) -> dict:
    """Translate the legacy field names without changing their values."""
    data = {
        "centers": np.asarray(legacy_case["centers"], dtype=float),
        "customers": np.asarray(legacy_case["customers"], dtype=float),
        "volume": np.asarray(legacy_case["volume"], dtype=float),
        "weight": np.asarray(legacy_case["weight"], dtype=float),
        "truck_volume": np.asarray(legacy_case["truck_volume"], dtype=float),
        "truck_weight": np.asarray(legacy_case["truck_weight"], dtype=float),
        "truck_fixed": float(legacy_case["truck_fixed"]),
        "truck_per_min": float(legacy_case["truck_per_min"]),
        "truck_minutes": np.asarray(legacy_case["truck_minutes"], dtype=float),
        "unassigned": np.asarray(legacy_case["unassigned"], dtype=float),
        "cancellation": np.asarray(legacy_case["cancellation"], dtype=float),
        "early": np.asarray(legacy_case["early"], dtype=float),
        "late": np.asarray(legacy_case["late"], dtype=float),
        "window_open": np.asarray(legacy_case["window_open"], dtype=float),
        "window_close": np.asarray(legacy_case["window_close"], dtype=float),
        "winds": np.asarray(legacy_case["winds"], dtype=float),
        "probabilities": np.asarray(legacy_case["probabilities"], dtype=float),
        "airspeed": float(legacy_case["airspeed"]),
        "empty_airspeed": float(legacy_case["empty_airspeed"]),
        "horizon": float(legacy_case["horizon"]),
        "endurance": float(legacy_case["endurance"]),
        "drone_per_min": float(legacy_case["drone_per_min"]),
        "wind_limit": float(legacy_case["wind_limit"]),
    }
    flight_u, flight_v, flight_E = common.flights(data)
    data.update(flight_u=flight_u, flight_v=flight_v, flight_E=flight_E)
    return data


def write_summary_csv(output: Path, records: list[dict]) -> None:
    """Write a compact CSV without leaking detailed JSON-only fields."""
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case", "method", "seed", "status_label", "runtime_seconds", "objective", "bound", "gap", "cancelled"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for record in records:
            result = record["solver_result"]
            writer.writerow({**record, **{key: result.get(key) for key in ("objective", "bound", "gap", "cancelled")}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="legacy case ID; may be repeated")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--limit", type=float, default=3600.0, help="seconds per method-case-seed solve")
    parser.add_argument("--run-id", default=None, help="new results folder name")
    parser.add_argument("--rebuild-summary", metavar="RUN_ID", help="rebuild summary.csv from an interrupted run without solving")
    args = parser.parse_args()
    if args.rebuild_summary:
        output = RESULTS_DIR / args.rebuild_summary
        paths = sorted(output.glob("*_s*.json"))
        if not output.is_dir() or not paths:
            parser.error(f"No per-task JSON records found in {output}")
        records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        write_summary_csv(output, records)
        print(f"Rebuilt {output / 'summary.csv'} from {len(records)} saved task records.")
        return
    if args.limit <= 0:
        parser.error("--limit must be positive")
    source = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    cases = source["cases"]
    selected = args.case or sorted(cases)
    missing = sorted(set(selected) - set(cases))
    if missing:
        parser.error(f"Unknown case IDs: {missing}")

    import gurobipy as gp

    smoke = gp.Model("license_smoke_test")
    smoke.dispose()
    run_id = args.run_id or datetime.now().strftime("legacy_all_drop_%Y%m%d_%H%M%S")
    output = RESULTS_DIR / run_id
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for case_id in selected:
        payload = cases[case_id]
        data = all_drop_data(payload["case"])
        settings = dict(payload["settings"])
        for seed in args.seeds:
            for method in ("p1", "wasserstein"):
                started = time.perf_counter()
                log = output / f"{case_id}_{method}_s{seed}.log"
                try:
                    result = strengthened.solve(data, method, settings, limit=args.limit, seed=seed, log=str(log))
                    status = "optimal" if result.get("status") == 2 else "nonoptimal_or_time_limit"
                except Exception as error:  # retain evidence for failed solves
                    result, status = {"error": repr(error)}, "error"
                record = {
                    "case": case_id,
                    "method": method,
                    "seed": seed,
                    "status_label": status,
                    "runtime_seconds": time.perf_counter() - started,
                    "limit_seconds": args.limit,
                    "risk_parameters": settings,
                    "solver_result": result,
                    "second_stage_cancellation": True,
                    "log_file": log.name,
                }
                records.append(record)
                (output / f"{case_id}_{method}_s{seed}.json").write_text(
                    json.dumps(json_safe(record), ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"{len(records)}/{len(selected) * len(args.seeds) * 2} {case_id} {method} s{seed}: {status}", flush=True)

    write_summary_csv(output, records)
    (output / "run_info.json").write_text(json.dumps(json_safe({
        "input": str(INPUT_FILE), "input_sha256": sha256(INPUT_FILE), "selected_cases": selected,
        "seeds": args.seeds, "model": "allow_drop_lbbd.strengthened", "second_stage_cancellation": True,
        "records": len(records), "gurobi_version": list(gp.gurobi.version()),
    }), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
