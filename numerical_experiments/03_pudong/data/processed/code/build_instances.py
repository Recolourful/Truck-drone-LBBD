"""Attach Pudong wind scenarios to the 50 independently generated cases."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
FRAMEWORK = ROOT.with_name("02_shangchuan")


if __name__ == "__main__":
    sys.path.insert(0, str(FRAMEWORK / "data/processed/code"))
    from build_instances import main

    calibration = json.loads(
        (ROOT / "code/shared/experiment_parameters.json").read_bytes()
    )["calibration"]
    source = ROOT / calibration["weather_source"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != calibration["weather_sha256"]:
        raise ValueError("The weather source changed. Rebuild the wind scenarios before building instances.")
    main(
        data_dir=ROOT / "data",
        source_cases=ROOT / "data/processed/base_instances",
        dataset="Pudong Solomon-derived cases with 2021 wind scenarios",
        weather_source=(
            f"ISD-Lite station 583211, 2021; {calibration['valid_wind_records']} "
            f"valid wind vectors; SHA256 {calibration['weather_sha256']}"
        ),
    )
