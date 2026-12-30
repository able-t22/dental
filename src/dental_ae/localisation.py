"""TDOA-style source inversion and dual-hypothesis attribution."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, correlate, correlation_lags, sosfiltfilt

from .acoustics import propagation_delays_and_gains
from .config import SimulationConfig
from .geometry import RemainingStock


def estimate_arrival_samples(signal: np.ndarray, sample_rate_hz: float = 2.0e6) -> np.ndarray:
    """Estimate relative channel arrival samples using band-limited cross-correlation."""
    channels = np.asarray(signal, dtype=float)
    if channels.ndim != 2 or channels.shape[0] < 2:
        raise ValueError("signal must have shape [at least two sensors, samples]")
    sos = butter(3, [75e3, min(450e3, sample_rate_hz * 0.45)],
                 btype="bandpass", fs=sample_rate_hz, output="sos")
    filtered = np.asarray([sosfiltfilt(sos, ch) for ch in channels])
    reference = filtered[0] - filtered[0].mean()
    arrivals = [0.0]
    for channel in filtered[1:]:
        candidate = channel - channel.mean()
        corr = correlate(candidate, reference, mode="full", method="fft")
        lags = correlation_lags(len(candidate), len(reference), mode="full")
        max_lag = min(len(candidate) // 3, 80)
        valid = np.abs(lags) <= max_lag
        lag = float(lags[valid][int(np.argmax(np.abs(corr[valid])))])
        arrivals.append(lag)
    return np.asarray(arrivals)


def localise_from_arrivals(arrival_samples: np.ndarray, stock: RemainingStock,
                           config: SimulationConfig, grid_shape: tuple[int, int, int] = (13, 9, 5)
                           ) -> tuple[np.ndarray, float]:
    """Grid-search source location by matching relative arrival times.

    This uses the same simplified propagation assumptions as the generator;
    error is an internal simulation consistency check, not physical validation.
    """
    observed = np.asarray(arrival_samples, dtype=float) * config.dt_s
    observed_rel = observed - observed[0]
    xs = np.linspace(1.0, stock.length_mm - 1.0, grid_shape[0])
    ys = np.linspace(1.0, stock.width_mm - 1.0, grid_shape[1])
    zs = np.linspace(1.0, stock.height_mm - 1.0, grid_shape[2])
    best_point = np.array([stock.length_mm / 2, stock.width_mm / 2, stock.height_mm / 2])
    best_error = np.inf
    for x in xs:
        for y in ys:
            for z in zs:
                candidate = np.array([x, y, z])
                if not stock.contains_solid(candidate):
                    continue
                predicted, _ = propagation_delays_and_gains(candidate, config.sensor_positions, stock, config)
                predicted_rel = predicted - predicted[0]
                error = float(np.mean((observed_rel - predicted_rel) ** 2))
                if error < best_error:
                    best_error, best_point = error, candidate

    def residual_vector(point: np.ndarray) -> np.ndarray:
        predicted, _ = propagation_delays_and_gains(point, config.sensor_positions, stock, config)
        return (predicted - predicted[0]) - observed_rel

    refined = least_squares(
        residual_vector, x0=best_point,
        bounds=([0.25, 0.25, 0.25],
                [stock.length_mm - 0.25, stock.width_mm - 0.25, stock.height_mm - 0.25]),
        max_nfev=45, loss="soft_l1",
    )
    refined_point = refined.x
    if stock.contains_solid(refined_point):
        best_point = refined_point
        best_error = float(np.mean(residual_vector(best_point) ** 2))
    return best_point, float(np.sqrt(best_error) * 1e6)


def dual_hypothesis_score(arrival_samples: np.ndarray, tool_position_mm: np.ndarray,
                          stock: RemainingStock, config: SimulationConfig,
                          internal_result: tuple[np.ndarray, float] | None = None,
                          internal_grid_shape: tuple[int, int, int] = (9, 7, 4)
                          ) -> dict[str, object]:
    """Compare tool-contact-only and internal-source hypotheses using TDOA residuals."""
    observed = np.asarray(arrival_samples, dtype=float) * config.dt_s
    observed_rel = observed - observed[0]

    def residual(source: np.ndarray) -> float:
        predicted, _ = propagation_delays_and_gains(source, config.sensor_positions, stock, config)
        predicted_rel = predicted - predicted[0]
        return float(np.sqrt(np.mean((observed_rel - predicted_rel) ** 2)) * 1e6)

    offsets = ((0, 0, 0), (0.7, 0, 0), (-0.7, 0, 0), (0, 0.6, 0), (0, 0, -0.5))
    tool_candidates = [np.asarray(tool_position_mm, dtype=float) + np.array(d) for d in offsets]
    tool_error = min(residual(point) for point in tool_candidates)
    if internal_result is None:
        internal_point, internal_error = localise_from_arrivals(
            arrival_samples, stock, config, internal_grid_shape
        )
    else:
        internal_point, internal_error = internal_result
    attribution = "internal_source_supported" if internal_error < tool_error else "tool_contact_supported"
    return {
        "tool_contact_residual_us": tool_error,
        "internal_source_residual_us": internal_error,
        "estimated_internal_source_mm": internal_point.tolist(),
        "attribution": attribution,
        "residual_margin_us": float(tool_error - internal_error),
    }
