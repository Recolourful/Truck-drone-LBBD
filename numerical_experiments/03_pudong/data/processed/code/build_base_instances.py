"""Generate independent Solomon-derived geometry for the ten Pudong scales."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/source/solomon/original"
OUTPUT = ROOT / "data/processed/base_instances"
SCALES = (
    (22, 10, 5), (22, 10, 8), (44, 20, 10), (44, 20, 15),
    (66, 30, 15), (66, 30, 22), (88, 40, 20), (88, 40, 30),
    (110, 50, 25), (110, 50, 38),
)


def main():
    sys.path.insert(0, str(ROOT.parents[2] / "tools/旧"))
    from generate_instances import build_instance

    operations = json.loads((ROOT / "code/shared/experiment_parameters.json").read_bytes())["operations"]
    # The shared generator requires scenario columns. Geometry is independent of
    # these columns, which are populated later by the flight-matrix builder.
    empty_scenarios = pd.DataFrame(columns=[
        "nominal_probability", "wind_x_east_ms", "wind_y_north_ms",
    ])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/instance_seeds.csv").open(encoding="utf-8-sig", newline="") as stream:
        cases = {row["case"]: row for row in csv.DictReader(stream)}
    expected = {f"i{index:02d}{slot}" for index in range(1, len(SCALES) + 1) for slot in range(1, 6)}
    if cases.keys() != expected:
        raise ValueError("instance_seeds.csv must contain the five cases for each scale")
    for case, row in sorted(cases.items()):
        demands, centers, trucks = SCALES[int(case[1:3]) - 1]
        source = SOURCE / row["source"]
        seed = int(row["seed"])
        payload = build_instance(
            source, empty_scenarios, demands, centers, trucks, seed,
            coordinate_scale_km=0.4, horizon=operations["horizon_min"],
            minimum_distance_km=6.0, maximum_distance_km=18.0,
        )
        payload["units"]["penalty_time"] = "minutes"
        for key in ("training_scenario_count", "nominal_probabilities", "wind_east_ms", "wind_north_ms"):
            del payload[key]
        payload["source"].update(
            solomon_class=row["solomon_class"], sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )
        (OUTPUT / f"{case}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    print(f"Generated {len(SCALES) * 5} independent base instances in {OUTPUT}")


if __name__ == "__main__":
    main()
