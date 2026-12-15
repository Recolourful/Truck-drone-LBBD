"""Build Pudong 2021 wind scenarios and calibrate the norm radii."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from pandas import read_csv


ROOT = Path(__file__).resolve().parents[3]
FRAMEWORK = ROOT.with_name("02_shangchuan")
SOURCE = ROOT / "583211-99999-2021"
PARAMETERS = ROOT / "code/shared/experiment_parameters.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-scenarios", action="store_true")
    args = parser.parse_args()
    # This entry point has the same filename as the shared module.
    sys.path.insert(0, str(FRAMEWORK / "data/processed/code"))
    from build_wind_diagnostics import EXPERIMENT_K, build_diagnostics, load_wind_records

    observations = load_wind_records(SOURCE)
    if observations.empty or not observations.timestamp_utc.is_unique:
        raise ValueError("Pudong observations must contain unique UTC timestamps")
    if not observations.timestamp_utc.str.startswith("2021-").all():
        raise ValueError("Pudong training observations must be from 2021")
    processed = ROOT / "data/processed"
    build_diagnostics(
        observations, processed / "scenarios", processed / "diagnostics",
        args.replace_scenarios,
    )
    centers = read_csv(processed / "scenarios/cluster_centers.csv")
    centers["speed_ms"] = np.hypot(centers.wind_x_east_ms, centers.wind_y_north_ms)
    strongest = centers.loc[centers.groupby("K").speed_ms.idxmax()]
    strongest.to_csv(processed / "diagnostics/max_wind_scenario_by_k.csv", index=False)
    diagnostics = read_csv(processed / "diagnostics/k_clustering_diagnostics.csv")
    candidates = diagnostics[diagnostics.K.isin(EXPERIMENT_K)].sort_values("K").copy()
    log_k = np.log2(candidates.K)
    k_span = (log_k - log_k.min()) / (log_k.max() - log_k.min())
    sse = candidates.SSE_m2_per_s2
    sse_range = sse.max() - sse.min()
    sse_span = (sse - sse.min()) / sse_range if sse_range > 0 else k_span
    candidates["elbow_score"] = (1 - k_span - sse_span).round(12)
    # Use silhouette to distinguish the near-elbow candidates.
    near_elbow = candidates[candidates.elbow_score >= candidates.elbow_score.max() - 0.02]
    selected = near_elbow.sort_values(["silhouette_sampled", "K"], ascending=[False, True]).iloc[0]
    candidates.to_csv(processed / "diagnostics/scenario_selection.csv", index=False)
    (processed / "diagnostics/scenario_selection.json").write_text(
        json.dumps({"K": int(selected.K)}, indent=2) + "\n", encoding="utf-8",
    )

    speeds = [int(line.split()[8]) for line in SOURCE.read_text(encoding="ascii").splitlines()]
    n = len(observations)
    parameters = json.loads(
        (PARAMETERS if PARAMETERS.exists() else FRAMEWORK / "code/shared/experiment_parameters.json").read_bytes()
    )
    calibration = parameters["calibration"]
    beta_p1 = calibration["p1_beta_l1"]
    beta_p2 = calibration["p2_beta_l1"]
    beta_inf = calibration["p2_beta_linf"]

    def l1_radius(k, beta):
        return min(2.0, math.sqrt(max(8 * math.log(2 / beta), 4 * k) / n))

    calibration.update(
        weather_source=SOURCE.name,
        weather_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        raw_weather_records=len(speeds),
        missing_wind_speed_records=speeds.count(-9999),
        valid_wind_speed_records=len(speeds) - speeds.count(-9999),
        valid_wind_records=n,
        radii_by_K={
            str(k): {
                "p1": {"gamma": l1_radius(k, beta_p1)},
                "p2": {"gamma": l1_radius(k, beta_p2),
                       "psi": math.sqrt(math.log(2 * k / beta_inf) / (2 * n))},
            }
            for k in EXPERIMENT_K
        },
    )
    PARAMETERS.parent.mkdir(parents=True, exist_ok=True)
    temporary = PARAMETERS.with_suffix(".tmp")
    temporary.write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    temporary.replace(PARAMETERS)
    winds = observations.iloc[:, 1:].to_numpy()
    print(f"Calibration uses {n} vectors. Largest accepted wind: {np.linalg.norm(winds, axis=1).max():.1f} m/s")


if __name__ == "__main__":
    main()
