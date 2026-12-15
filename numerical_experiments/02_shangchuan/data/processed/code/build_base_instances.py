"""Recover the experiment geometry from the Solomon-derived workbooks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2]
SOLOMON_ROOT = DATA / "source/solomon/original"
WORKBOOKS = DATA / "source/solomon/workbooks"
OUTPUT = DATA / "processed/base_instances"

def _required_count(info: pd.DataFrame, parameter: str) -> int:
    values = info.loc[info['Parameter'].astype(str).str.strip() == parameter, 'Value']
    if values.empty:
        raise ValueError(f'Instance_Info is missing {parameter!r}')
    return int(values.iloc[0])

def _recover_coordinates(distance_km: np.ndarray) -> np.ndarray:
    """Recover a 2D layout from a Euclidean distance matrix."""
    count = len(distance_km)
    centering = np.eye(count) - np.ones((count, count)) / count
    gram = -0.5 * centering @ distance_km ** 2 @ centering
    (eigenvalues, eigenvectors) = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    if eigenvalues[1] < -1e-06:
        raise ValueError('Distance_Matrix is not Euclidean.')
    coordinates = eigenvectors[:, :2] * np.sqrt(np.clip(eigenvalues[:2], 0.0, None))
    reconstructed = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    error = float(np.max(np.abs(reconstructed - distance_km)))
    if error > 1e-05:
        raise ValueError(f'Could not recover coordinates accurately (max error {error:.6g} km).')
    return coordinates - coordinates[0]

def _solomon_customers(instance_name: str) -> np.ndarray | None:
    """Return Solomon customer coordinates, or None when the source is absent."""
    name = instance_name.strip().lower().removesuffix('.txt')
    for source in SOLOMON_ROOT.glob(f'{name}.txt'):
        rows: list[list[float]] = []
        started = False
        for line in source.read_text(encoding='utf-8', errors='replace').splitlines():
            fields = line.split()
            if fields[:2] == ['CUST', 'NO.']:
                started = True
                continue
            if started and len(fields) == 7:
                try:
                    rows.append([float(value) for value in fields])
                except ValueError:
                    pass
        if len(rows) >= 2:
            return np.asarray(rows[1:], dtype=float)[:, 1:3]
    return None

def build_base(path: Path) -> dict:
    parameters = DATA.parent / "code/shared/experiment_parameters.json"
    operations = json.loads(parameters.read_bytes())["operations"]
    sheets = pd.read_excel(path, sheet_name=None)
    info = sheets["Instance_Info"]
    centers = _required_count(info, "Number of Depots")
    customers = _required_count(info, "Number of Customers")
    trucks = _required_count(info, "Number of vehicles")
    source_name = str(sheets["Instance_Extra_Info"].set_index("Parameter").loc["Instance Name", "Value"])
    if _solomon_customers(source_name) is None:
        raise FileNotFoundError(f"Missing Solomon source for {path.name}: {source_name}")
    distances = sheets["Distance_Matrix"].iloc[:, 1:].to_numpy(dtype=float) / 1000
    if distances.shape != (1 + centers + customers,) * 2:
        raise ValueError(f"Unexpected distance matrix shape in {path.name}")
    # Preserve the historical MDS axes used by the published case files.
    coordinates = _recover_coordinates(distances)
    demand = sheets["Demand_Parameters"].iloc[:customers]
    vehicles = sheets["Vehicles"].iloc[:trucks]
    return {
        "schema_version": "revised-model-v1",
        "units": {
            "distance": "km", "time": "minutes", "wind": "m/s",
            "cost": "legacy monetary units",
            "penalty_time": operations["penalties"]["legacy_rate_time_unit"],
        },
        "center_xy": coordinates[1:1 + centers].round(6).tolist(),
        "demand_xy": coordinates[1 + centers:].round(6).tolist(),
        "demand_volume": demand["Volume_V_j"].astype(float).tolist(),
        "demand_weight": demand["Weight_W_j"].astype(float).tolist(),
        "window_open": (demand["Time_Window_Lower_w_underline"].astype(float) * 60).tolist(),
        "window_close": (demand["Time_Window_Upper_w_overbar"].astype(float) * 60).tolist(),
        "early_penalty": demand["Early_Penalty_c1"].astype(float).tolist(),
        "late_penalty": demand["Late_Penalty_c2"].astype(float).tolist(),
        "unassigned_penalty": demand["Unserved_Penalty_c3"].astype(float).tolist(),
        "truck_volume_capacity": vehicles["Volume_Capacity_Q_v"].astype(float).tolist(),
        "truck_weight_capacity": vehicles["Weight_Capacity_W_v"].astype(float).tolist(),
        "loaded_airspeed_ms": operations["loaded_airspeed_ms"],
        "empty_airspeed_ms": operations["empty_airspeed_ms"],
    }


def main() -> None:
    books = sorted(WORKBOOKS.glob("*.xlsx"))
    if not books:
        raise FileNotFoundError(WORKBOOKS)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for book in books:
        payload = build_base(book)
        (OUTPUT / f"{book.stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    print(f"Generated {len(books)} base instances")


if __name__ == "__main__":
    main()

