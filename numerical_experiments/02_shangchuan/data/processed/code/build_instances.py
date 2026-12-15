"""Build deterministic allow-cancel inputs from the colocated source files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[2]
SOURCE_CASES = DATA / "processed/base_instances"
from flight_times import directional_times

K_VALUES = (4, 8, 16, 32)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(
    *,
    data_dir: Path = DATA,
    source_cases: Path = SOURCE_CASES,
    dataset: str = "Original Beijing spatial cases with Shangchuan Island 2021 wind scenarios",
    weather_source: str = "ISD-Lite station 596730, 2021, 2844 valid observations used to form the supplied scenario manifests",
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace generated instances")
    parser.add_argument("--cases", nargs="+", help="case IDs, for example i011 i012")
    parser.add_argument("--K", nargs="+", type=int, choices=K_VALUES, default=list(K_VALUES))
    args = parser.parse_args()

    output = data_dir / "instances"
    scenario_dir = data_dir / "processed/scenarios"
    parameters = data_dir.parent / "code/shared/experiment_parameters.json"
    operations = json.loads(parameters.read_bytes())["operations"]
    flight_time_limit = min(operations["horizon_min"], operations["endurance_min"])

    cases = sorted(source_cases.glob("*.json"))
    if len(cases) != 50:
        raise FileNotFoundError(f"Expected 50 source cases in {source_cases}, found {len(cases)}")
    if args.cases:
        selected = {case.lower() for case in args.cases}
        cases = [path for path in cases if path.stem.lower() in selected]
        if len(cases) != len(selected):
            raise ValueError(f"Unknown case ID in {sorted(selected)}")

    output.mkdir(parents=True, exist_ok=True)
    originals = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in cases}
    sizes = {
        name: f"D{len(raw['demand_xy'])}_C{len(raw['center_xy'])}_V{len(raw['truck_volume_capacity'])}"
        for name, raw in originals.items()
    }
    collisions = [
        output / sizes[case.stem] / case.stem / f"K{k}" / "instance.json"
        for case in cases for k in args.K
        if (output / sizes[case.stem] / case.stem / f"K{k}" / "instance.json").exists()
    ]
    if collisions and not args.force:
        raise FileExistsError(f"Generated input already exists: {collisions[0]}. Pass --force to replace it.")

    scenario_frames = {}
    scenario_hashes = {}
    for k in args.K:
        manifest = scenario_dir / f"K{k}_scenarios.csv"
        frame = pd.read_csv(manifest).sort_values("scenario_id")
        required = {"nominal_probability", "wind_x_east_ms", "wind_y_north_ms"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Scenario file {manifest} is missing required columns")
        if len(frame) != k or frame["scenario_id"].tolist() != list(range(1, k+1)):
            raise ValueError(f"Unexpected scenario IDs in {manifest}")
        if not np.isclose(frame["nominal_probability"].sum(), 1.0):
            raise ValueError(f"Scenario probabilities in {manifest} do not sum to one")
        scenario_frames[k] = frame
        scenario_hashes[str(k)] = sha256(manifest)

    records = []
    for case_path in cases:
        original = originals[case_path.stem]
        size = sizes[case_path.stem]
        case_dir = output / size / case_path.stem
        case_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(case_path, case_dir / "base.json")
        for k, frame in scenario_frames.items():
            payload = dict(original)
            payload.update(
                nominal_probabilities=frame["nominal_probability"].astype(float).tolist(),
                wind_east_ms=frame["wind_x_east_ms"].astype(float).tolist(),
                wind_north_ms=frame["wind_y_north_ms"].astype(float).tolist(),
                training_scenario_count=k,
                calm_scenario_index=None,
                truck_fixed_cost=[operations["truck_fixed_cost"]] * len(original["truck_volume_capacity"]),
                loaded_airspeed_ms=operations["loaded_airspeed_ms"],
                empty_airspeed_ms=operations["empty_airspeed_ms"],
                cancellation_penalty=list(original["unassigned_penalty"]),
                flight_matrix_file="flight_times.npz",
            )
            name = f"{size}/{case_path.stem}/K{k}"
            destination = output / name
            destination.mkdir(parents=True, exist_ok=True)
            instance_path = destination / "instance.json"
            instance_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            outbound, returned, aerodynamic = directional_times(payload)
            feasible = aerodynamic & ((outbound + returned) <= flight_time_limit)
            np.savez_compressed(
                destination / "flight_times.npz",
                flight_u=np.where(feasible, outbound, 0),
                flight_v=np.where(feasible, returned, 0),
                flight_E=feasible,
                flight_time_limit_min=flight_time_limit,
                outbound_time=outbound,
                return_time=returned,
                aerodynamic_feasible=aerodynamic,
                airspeeds_ms=[payload["loaded_airspeed_ms"], payload["empty_airspeed_ms"]],
            )
            records.append(
                {
                    "case_id": case_path.stem,
                    "name": f"{case_path.stem}_K{k}_{size}",
                    "base_instance": f"{size}/{case_path.stem}/base.json",
                    "instance": f"{name}/instance.json",
                    "flight_matrix": f"{name}/flight_times.npz",
                    "source_case": case_path.name,
                    "source_case_sha256": sha256(case_path),
                    "scenario_file": f"K{k}_scenarios.csv",
                    "scenario_sha256": scenario_hashes[str(k)],
                    "K": k,
                    "cancellation_penalty_rule": "cancellation_penalty[j] = unassigned_penalty[j]",
                }
            )

    manifest_path = output / "instance_manifest.json"
    previous_records = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_records = {item["instance"]: item for item in previous.get("instances", [])}
    for record in records:
        previous_records[record["instance"]] = record
    all_records = [
        previous_records[name]
        for name in sorted(previous_records)
        if (output / name).is_file()
    ]
    manifest = {
        "dataset": dataset,
        "weather_source": weather_source,
        "spatial_source_count": len({record["case_id"] for record in all_records}),
        "generated_input_count": len(all_records),
        "training_holdout_split": "none",
        "truck_fixed_cost": operations["truck_fixed_cost"],
        "cancellation_penalty_rule": "kappa_j equals the existing first-stage unassigned penalty c3_j",
        "scenario_files_sha256": {str(record["K"]): record["scenario_sha256"] for record in all_records},
        "instances": all_records,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(records)} inputs in {output}")


if __name__ == "__main__":
    main()
