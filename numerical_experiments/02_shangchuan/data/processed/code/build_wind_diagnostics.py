"""Create K-means SSE and silhouette diagnostics from Shangchuan 2021 winds."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "source" / "weather" / "596730-99999-2021.txt"
OUTPUT = ROOT / "processed" / "diagnostics"
SCENARIOS = ROOT / "processed" / "scenarios"
EXPERIMENT_K = (4, 8, 16, 32)
K_VALUES = [*range(2, 21), 24, 28, 32]
SEED = 2021
# A fixed 750-record sample keeps the O(K n^2) silhouette diagnostic timely
# while preserving a common, reproducible comparison set across all K values.
SILHOUETTE_SAMPLE_SIZE = 750


def load_wind_records(path: Path) -> pd.DataFrame:
    """Read valid ISD-Lite wind records as east/north vectors in m/s.

    ISD direction is meteorological ``from`` direction in degrees from north.
    Negating its east/north components produces the direction of air motion.
    """
    records = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 9:
                continue
            direction, speed_tenths = int(fields[7]), int(fields[8])
            if direction == -9999 or speed_tenths == -9999:
                continue
            speed = speed_tenths / 10.0
            angle = np.deg2rad(direction)
            time = datetime(*map(int, fields[:4]))
            records.append((time.isoformat(), -speed * np.sin(angle), -speed * np.cos(angle)))
    return pd.DataFrame(records, columns=["timestamp_utc", "wind_x_east_ms", "wind_y_north_ms"])


def build_diagnostics(
    observations: pd.DataFrame,
    scenarios: Path,
    output: Path,
    replace_scenarios: bool = False,
) -> None:
    winds = observations.iloc[:, 1:].to_numpy()
    scenarios.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    observations.to_csv(scenarios / "wind_observations.csv", index=False)
    assignments = observations[["timestamp_utc"]].copy()
    memberships = []
    rows = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=50, max_iter=500)
        with threadpool_limits(limits=1):
            labels = model.fit_predict(winds)
            silhouette = silhouette_score(
                winds, labels, sample_size=SILHOUETTE_SAMPLE_SIZE, random_state=SEED
            )
        centers = model.cluster_centers_
        order = np.lexsort((np.linalg.norm(centers, axis=1),
                            np.degrees(np.arctan2(centers[:, 1], centers[:, 0])) % 360))
        centers = centers[order]
        scenario_ids = np.argsort(order)[labels] + 1
        counts = np.bincount(scenario_ids, minlength=k+1)[1:]
        frame = pd.DataFrame({
            "scenario_id": np.arange(1, k+1),
            "nominal_probability": counts / len(winds),
            "wind_x_east_ms": centers[:, 0],
            "wind_y_north_ms": centers[:, 1],
        })
        if k in EXPERIMENT_K:
            path = scenarios / f"K{k}_scenarios.csv"
            if path.exists() and not replace_scenarios:
                historical = pd.read_csv(path)
                if not np.allclose(frame.to_numpy(), historical.to_numpy(), rtol=0, atol=1e-10):
                    raise ValueError(f"Reclustered scenarios differ from {path}")
                frame = historical
            else:
                frame.to_csv(path, index=False)
        assignments[f"K{k}"] = scenario_ids
        memberships.append(frame.assign(K=k, observation_count=counts))
        rows.append({
            "K": k,
            "SSE_m2_per_s2": model.inertia_,
            "silhouette_sampled": silhouette,
            "n_observations": len(winds),
            "silhouette_sample_size": min(SILHOUETTE_SAMPLE_SIZE, len(winds)),
            "seed": SEED,
            "n_init": 50,
        })
    assignments.to_csv(scenarios / "cluster_assignments.csv", index=False)
    pd.concat(memberships, ignore_index=True).to_csv(scenarios / "cluster_centers.csv", index=False)
    with (output / "k_clustering_diagnostics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} K diagnostics from {len(winds)} observations in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-scenarios", action="store_true")
    args = parser.parse_args()
    observations = load_wind_records(SOURCE)
    if len(observations) != 2844:
        raise ValueError(f"Expected 2844 wind observations, found {len(observations)}")
    build_diagnostics(observations, SCENARIOS, OUTPUT, args.replace_scenarios)


if __name__ == "__main__":
    main()
