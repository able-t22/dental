"""Sequence-level competing spatial/temporal source hypotheses."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax
from scipy.stats import t as student_t


def kalman_random_walk_smoother(points_mm: np.ndarray, measurement_std_mm: float = 1.8,
                                process_std_mm: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points_mm, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("points_mm must have shape [stages>=2, 3]")
    if measurement_std_mm <= 0 or process_std_mm <= 0:
        raise ValueError("standard deviations must be positive")
    eye = np.eye(3); r = measurement_std_mm**2; q = process_std_mm**2
    state = points[0].copy(); covariance = eye * (r + q)
    states, covariances = [state.copy()], [covariance.copy()]
    for z in points[1:]:
        covariance = covariance + eye * q
        gain = covariance @ np.linalg.inv(covariance + eye * r)
        state = state + gain @ (z - state)
        covariance = (eye - gain) @ covariance
        states.append(state.copy()); covariances.append(covariance.copy())
    return np.asarray(states), np.asarray(covariances)


def _student_score(values: np.ndarray, scale: float, df: float = 4.0) -> float:
    return float(np.sum(student_t.logpdf(np.asarray(values) / scale, df=df) - np.log(scale)))


def classify_trajectory_source(estimated_positions_mm: np.ndarray,
                               toolpath_positions_mm: np.ndarray, *,
                               measurement_std_mm: float = 1.8,
                               contact_offset_std_mm: float = 0.8,
                               internal_step_std_mm: float = 0.45,
                               ambiguity_threshold: float = 0.60) -> dict:
    """Compare toolpath-anchored residuals with internal-source random-walk increments.

    Normalised scores are model-relative, not calibrated posterior probabilities.
    """
    z = np.asarray(estimated_positions_mm, dtype=float)
    p = np.asarray(toolpath_positions_mm, dtype=float)
    if z.shape != p.shape or z.ndim != 2 or z.shape[1] != 3 or len(z) < 3:
        raise ValueError("both trajectories must have shape [stages>=3, 3]")
    if not np.isfinite(z).all() or not np.isfinite(p).all():
        raise ValueError("trajectories must be finite")
    contact_offset = np.median(z - p, axis=0)
    contact_scale = np.sqrt(measurement_std_mm**2 + contact_offset_std_mm**2)
    tool_score = _student_score((z - p - contact_offset)[1:], contact_scale)
    increments = np.diff(z, axis=0)
    internal_scale = np.sqrt(2 * measurement_std_mm**2 + internal_step_std_mm**2)
    internal_score = _student_score(increments, internal_scale)
    probs = softmax(np.asarray([tool_score, internal_score]) - max(tool_score, internal_score))
    idx = int(np.argmax(probs))
    labels = ("tool_contact_track", "internal_crack_track")
    decision = labels[idx] if probs[idx] >= ambiguity_threshold else "ambiguous"
    smooth, covariance = kalman_random_walk_smoother(
        z, measurement_std_mm=measurement_std_mm, process_std_mm=internal_step_std_mm
    )
    return {
        "decision": decision,
        "normalised_model_scores": {labels[0]: float(probs[0]), labels[1]: float(probs[1])},
        "confidence_score": float(probs[idx]),
        "tool_contact_log_score": float(tool_score),
        "internal_source_log_score": float(internal_score),
        "constant_contact_offset_mm": contact_offset.tolist(),
        "smoothed_internal_track_mm": smooth.tolist(),
        "internal_track_std_mm": np.sqrt(np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0)).tolist(),
    }
