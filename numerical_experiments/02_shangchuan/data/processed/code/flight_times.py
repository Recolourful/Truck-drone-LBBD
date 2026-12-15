"""Directional flight time calculation shared with the main experiment."""
import numpy as np

def compute_directional_flight_times(center_xy: np.ndarray, demand_xy: np.ndarray, wind_east_ms: np.ndarray, wind_north_ms: np.ndarray, loaded_airspeed_ms: float, empty_airspeed_ms: float, seconds_per_time_unit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return outbound times, return times, and positive-ground-speed flags."""
    centers = np.asarray(center_xy, dtype=float)
    demands = np.asarray(demand_xy, dtype=float)
    east = np.asarray(wind_east_ms, dtype=float)
    north = np.asarray(wind_north_ms, dtype=float)
    displacement = demands[None, :, :] - centers[:, None, :]
    distance_m = 1000.0 * np.linalg.norm(displacement, axis=2)
    heading = np.arctan2(displacement[..., 1], displacement[..., 0])
    wind_speed = np.hypot(east, north)[:, None, None]
    wind_heading = np.arctan2(north, east)[:, None, None]
    angle = wind_heading - heading[None, :, :]
    cross_sq = wind_speed ** 2 * np.sin(angle) ** 2

    def ground_speed(airspeed: float, sign: float) -> np.ndarray:
        radicand = airspeed ** 2 - cross_sq
        return np.where(radicand >= 0.0, np.sqrt(np.maximum(radicand, 0.0)) + sign * wind_speed * np.cos(angle), np.nan)
    outbound_speed = ground_speed(loaded_airspeed_ms, 1.0)
    return_speed = ground_speed(empty_airspeed_ms, -1.0)
    valid = (outbound_speed > 0.0) & (return_speed > 0.0)
    distance = distance_m[None, :, :]
    outbound = np.where(valid, distance / outbound_speed / seconds_per_time_unit, np.nan)
    returned = np.where(valid, distance / return_speed / seconds_per_time_unit, np.nan)
    return (outbound, returned, valid)

def directional_times(payload):
    return compute_directional_flight_times(
        payload["center_xy"], payload["demand_xy"], payload["wind_east_ms"],
        payload["wind_north_ms"], payload["loaded_airspeed_ms"],
        payload["empty_airspeed_ms"], 60.0,
    )
