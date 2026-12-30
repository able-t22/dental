"""Sensor-subset sensitivity for waveform-based 3D localisation.

The spread across leave-one-sensor-out solutions is a diagnostic of sensor
leverage. It is not a calibrated confidence interval or a physical uncertainty
bound; the acoustic forward model remains a simplified synthetic surrogate.
"""
from __future__ import annotations

import itertools
import numpy as np

from .config import SimulationConfig
from .geometry import RemainingStock
from .waveform_inversion import localise_waveforms


def leave_one_sensor_out_sensitivity(
    waveforms: np.ndarray,
    stock: RemainingStock,
    config: SimulationConfig,
    *,
    grid_shape: tuple[int, int, int] = (7, 5, 3),
    refinement_levels: int = 1,
    exclude_center_mm: np.ndarray | None = None,
    exclude_radius_mm: float = 0.0,
) -> dict:
    """Re-localise after omitting each sensor, then quantify estimate spread.

    For five or more sensors, every leave-one-out subset is evaluated. With
    exactly four sensors, the full-array result is returned and the omitted
    sensor analysis is flagged as unavailable because a three-sensor 3D
    solution is under-constrained in this project.
    """
    signals = np.asarray(waveforms, dtype=float)
    n_sensors = signals.shape[0]
    if signals.ndim != 2 or n_sensors != len(config.sensor_positions_mm):
        raise ValueError("waveforms must have shape [configured_sensors, samples]")
    if n_sensors < 4:
        raise ValueError("at least four sensors are required for this 3D diagnostic")

    full_point, full_loss, full_details = localise_waveforms(
        signals, stock, config, grid_shape=grid_shape,
        refinement_levels=refinement_levels,
        exclude_center_mm=exclude_center_mm, exclude_radius_mm=exclude_radius_mm,
    )
    if n_sensors < 5:
        return {
            "full_estimate_mm": full_point.tolist(),
            "full_coherence_loss": float(full_loss),
            "leave_one_out_available": False,
            "reason": "At least five sensors are required to omit one and retain four.",
            "evidence_type": "synthetic sensor-subset sensitivity diagnostic",
        }

    subset_points, subset_losses, omitted = [], [], []
    for omitted_index in range(n_sensors):
        mask = np.ones(n_sensors, dtype=bool)
        mask[omitted_index] = False
        point, loss, _ = localise_waveforms(
            signals, stock, config, grid_shape=grid_shape,
            sensor_mask=mask, refinement_levels=refinement_levels,
            exclude_center_mm=exclude_center_mm, exclude_radius_mm=exclude_radius_mm,
        )
        subset_points.append(point)
        subset_losses.append(loss)
        omitted.append(omitted_index)

    estimates = np.asarray(subset_points, dtype=float)
    distances = np.linalg.norm(estimates - full_point[None, :], axis=1)
    covariance = np.cov(estimates, rowvar=False) if len(estimates) > 1 else np.zeros((3, 3))
    return {
        "full_estimate_mm": full_point.tolist(),
        "full_coherence_loss": float(full_loss),
        "leave_one_out_available": True,
        "omitted_sensor_indices": omitted,
        "leave_one_out_estimates_mm": estimates.tolist(),
        "leave_one_out_coherence_losses": [float(v) for v in subset_losses],
        "mean_estimate_mm": estimates.mean(axis=0).tolist(),
        "coordinate_std_mm": estimates.std(axis=0, ddof=1).tolist(),
        "jackknife_spread_covariance_mm2": covariance.tolist(),
        "mean_distance_from_full_estimate_mm": float(distances.mean()),
        "p90_distance_from_full_estimate_mm": float(np.percentile(distances, 90)),
        "max_distance_from_full_estimate_mm": float(distances.max()),
        "sensitivity_spread_is_calibrated_confidence_interval": False,
        "full_solver_active_sensors": full_details["active_sensor_indices"],
        "evidence_type": "synthetic sensor-subset sensitivity diagnostic",
    }
