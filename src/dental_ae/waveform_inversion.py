"""Joint multi-channel waveform-coherence source inversion.

This module implements a simplified synthetic acoustic propagation surrogate.
It is not an elastic-wave FEM solver or a validated physical sensor model.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from .config import SimulationConfig
from .geometry import RemainingStock


def _solid(points: np.ndarray, stock: RemainingStock) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    inside = ((p[:, 0] >= 0) & (p[:, 0] <= stock.length_mm)
              & (p[:, 1] >= 0) & (p[:, 1] <= stock.width_mm)
              & (p[:, 2] >= 0) & (p[:, 2] <= stock.height_mm))
    ix = np.clip(np.rint(p[:, 0] / stock.length_mm * (stock.nx - 1)).astype(int), 0, stock.nx - 1)
    iy = np.clip(np.rint(p[:, 1] / stock.width_mm * (stock.ny - 1)).astype(int), 0, stock.ny - 1)
    iz = np.clip(np.rint(p[:, 2] / stock.height_mm * (stock.nz - 1)).astype(int), 0, stock.nz - 1)
    return inside & stock.occupancy[ix, iy, iz].astype(bool)


def _delays_many(points: np.ndarray, sensors: np.ndarray, stock: RemainingStock,
                 config: SimulationConfig, speed_mm_s: float) -> np.ndarray:
    """Vectorised straight-ray travel-time approximation with removed-stock penalty."""
    p = np.asarray(points, dtype=float)
    delta = sensors[None, :, :] - p[:, None, :]
    distance = np.linalg.norm(delta, axis=2)
    t = np.linspace(0.02, 0.98, 40)
    rays = p[:, None, None, :] + t[None, None, :, None] * delta[:, :, None, :]
    inside = ((rays[..., 0] >= 0) & (rays[..., 0] <= stock.length_mm)
              & (rays[..., 1] >= 0) & (rays[..., 1] <= stock.width_mm)
              & (rays[..., 2] >= 0) & (rays[..., 2] <= stock.height_mm))
    ix = np.clip(np.rint(rays[..., 0] / stock.length_mm * (stock.nx - 1)).astype(int), 0, stock.nx - 1)
    iy = np.clip(np.rint(rays[..., 1] / stock.width_mm * (stock.ny - 1)).astype(int), 0, stock.ny - 1)
    iz = np.clip(np.rint(rays[..., 2] / stock.height_mm * (stock.nz - 1)).astype(int), 0, stock.nz - 1)
    solid = stock.occupancy[ix, iy, iz].astype(bool)
    count = np.maximum(inside.sum(axis=2), 1)
    void_fraction = (inside & ~solid).sum(axis=2) / count
    return distance / speed_mm_s + 1.2e-6 * void_fraction


def _prepare_channels(waveforms: np.ndarray, config: SimulationConfig,
                       sensor_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(waveforms, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(config.sensor_positions_mm):
        raise ValueError("waveforms must have shape [configured_sensors, samples]")
    mask = np.ones(x.shape[0], dtype=bool) if sensor_mask is None else np.asarray(sensor_mask, dtype=bool)
    if mask.shape != (x.shape[0],) or mask.sum() < 3:
        raise ValueError("at least three configured sensors must remain active")
    active = np.flatnonzero(mask)
    high = min(450e3, config.sample_rate_hz * 0.45)
    low = min(75e3, high * 0.45)
    sos = butter(3, [low, high], btype="bandpass", fs=config.sample_rate_hz, output="sos")
    filtered = np.asarray([sosfiltfilt(sos, ch - np.mean(ch)) for ch in x[active]])
    return gaussian_filter1d(filtered, sigma=0.35, axis=1), active


def _coherence_scores(points: np.ndarray, channels: np.ndarray, sensors: np.ndarray,
                      stock: RemainingStock, config: SimulationConfig) -> np.ndarray:
    delays = _delays_many(points, sensors, stock, config, config.wave_speed_mm_s)
    rel_samples = (delays - delays[:, [0]]) / config.dt_s
    n_sensors, n_samples = channels.shape
    t = np.arange(n_samples, dtype=float)
    reference = channels[0]
    channel_scores = []
    for j in range(1, n_sensors):
        query = t[None, :] + rel_samples[:, j, None]
        valid = (query >= 0) & (query < n_samples)
        lo = np.floor(np.clip(query, 0, n_samples - 1)).astype(int)
        hi = np.minimum(lo + 1, n_samples - 1)
        frac = query - lo
        aligned = (channels[j][lo] * (1.0 - frac) + channels[j][hi] * frac) * valid
        ref = reference[None, :] * valid
        num = np.sum(ref * aligned, axis=1)
        den = np.sqrt(np.sum(ref**2, axis=1) * np.sum(aligned**2, axis=1)) + 1e-12
        channel_scores.append(num / den)
    return np.median(np.vstack(channel_scores), axis=0)


def localise_waveforms(
    waveforms: np.ndarray,
    stock: RemainingStock,
    config: SimulationConfig,
    grid_shape: tuple[int, int, int] = (9, 7, 5),
    *,
    sensor_mask: np.ndarray | None = None,
    exclude_center_mm: np.ndarray | None = None,
    exclude_radius_mm: float = 0.0,
    refine: bool = True,
) -> tuple[np.ndarray, float, dict]:
    """Estimate a 3D source by maximising median inter-sensor waveform coherence."""
    channels, active = _prepare_channels(waveforms, config, sensor_mask)
    sensors = config.sensor_positions[active]
    axes = [
        np.linspace(1.0, stock.length_mm - 1.0, grid_shape[0]),
        np.linspace(1.0, stock.width_mm - 1.0, grid_shape[1]),
        np.linspace(1.0, stock.height_mm - 1.0, grid_shape[2]),
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    valid = _solid(points, stock)
    if exclude_center_mm is not None and exclude_radius_mm > 0:
        valid &= np.linalg.norm(points - np.asarray(exclude_center_mm)[None, :], axis=1) >= exclude_radius_mm
    scores = _coherence_scores(points, channels, sensors, stock, config)
    scores[~valid] = -1.0
    best = points[int(np.argmax(scores))]
    best_score = float(np.max(scores))
    evaluated = len(points)
    if refine:
        step = np.array([
            stock.length_mm / max(grid_shape[0] - 1, 1),
            stock.width_mm / max(grid_shape[1] - 1, 1),
            stock.height_mm / max(grid_shape[2] - 1, 1),
        ])
        for _ in range(1):
            grids = [
                np.linspace(max(0.5, best[0] - step[0]), min(stock.length_mm - 0.5, best[0] + step[0]), 5),
                np.linspace(max(0.5, best[1] - step[1]), min(stock.width_mm - 0.5, best[1] + step[1]), 5),
                np.linspace(max(0.5, best[2] - step[2]), min(stock.height_mm - 0.5, best[2] + step[2]), 5),
            ]
            rx, ry, rz = np.meshgrid(*grids, indexing="ij")
            local_points = np.column_stack([rx.ravel(), ry.ravel(), rz.ravel()])
            local_valid = _solid(local_points, stock)
            if exclude_center_mm is not None and exclude_radius_mm > 0:
                local_valid &= np.linalg.norm(local_points - np.asarray(exclude_center_mm)[None, :], axis=1) >= exclude_radius_mm
            local_scores = _coherence_scores(local_points, channels, sensors, stock, config)
            local_scores[~local_valid] = -1.0
            k = int(np.argmax(local_scores))
            if local_scores[k] > best_score:
                best, best_score = local_points[k], float(local_scores[k])
            evaluated += len(local_points)
    return best, float(1.0 - best_score), {
        "active_sensor_indices": active.tolist(),
        "median_channel_coherence": best_score,
        "coherence_loss": float(1.0 - best_score),
        "candidate_points_evaluated": evaluated,
        "excluded_tool_zone_radius_mm": float(exclude_radius_mm),
        "model": "fixed-speed simplified ray/attenuation waveform-coherence inversion",
        "evidence_type": "synthetic-only",
    }


def score_dual_hypothesis(waveforms: np.ndarray, tool_position_mm: np.ndarray,
                          internal_position_mm: np.ndarray, stock: RemainingStock,
                          config: SimulationConfig, threshold: float = 0.03) -> dict:
    """Compare local tool-contact candidates with an internal-source candidate."""
    channels, active = _prepare_channels(waveforms, config)
    sensors = config.sensor_positions[active]
    origin = np.asarray(tool_position_mm, dtype=float)
    axis = (-1.2, -0.6, 0.0, 0.6, 1.2)
    offsets = np.asarray([(a, b, c) for a in axis for b in axis for c in axis], dtype=float)
    tool_candidates = origin[None, :] + offsets
    tool_candidates = tool_candidates[_solid(tool_candidates, stock)]
    tool_score = float(np.max(_coherence_scores(tool_candidates, channels, sensors, stock, config)))
    internal_score = float(_coherence_scores(
        np.asarray(internal_position_mm, dtype=float)[None, :], channels, sensors, stock, config
    )[0])
    margin = internal_score - tool_score
    decision = ("internal_source_supported" if margin > threshold else
                "tool_contact_supported" if margin < -threshold else "ambiguous")
    return {
        "tool_contact_coherence": tool_score,
        "internal_source_coherence": internal_score,
        "internal_minus_tool_margin": float(margin),
        "decision_threshold": float(threshold),
        "decision": decision,
        "score_is_calibrated_probability": False,
    }
