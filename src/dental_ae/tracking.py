"""Temporal trajectory consistency analysis for synthetic AE source sequences."""

from __future__ import annotations

import numpy as np

from .acoustics import simulate_multichannel_event
from .config import SimulationConfig
from .dataset import make_toolpath_stage
from .geometry import RemainingStock
from .localisation import estimate_arrival_samples, localise_from_arrivals


def _smooth_track(points: np.ndarray, alpha: float = 0.78) -> np.ndarray:
    """Causal exponential smoothing used only to suppress frame-to-frame jitter."""
    points = np.asarray(points, dtype=float)
    smoothed = points.copy()
    for i in range(1, len(points)):
        smoothed[i] = alpha * points[i] + (1.0 - alpha) * smoothed[i - 1]
    return smoothed


def _track_features(estimated: np.ndarray, toolpath: np.ndarray) -> dict[str, float]:
    steps = np.diff(estimated, axis=0)
    tool_steps = np.diff(toolpath, axis=0)
    step_norms = np.linalg.norm(steps, axis=1)
    toolpath_error = np.linalg.norm(estimated - toolpath, axis=1)
    path_length = float(step_norms.sum())
    toolpath_length = float(np.linalg.norm(tool_steps, axis=1).sum())
    if len(steps) and np.linalg.norm(steps) > 0 and np.linalg.norm(tool_steps) > 0:
        alignment = float(np.sum(steps * tool_steps) / (
            np.linalg.norm(steps) * np.linalg.norm(tool_steps) + 1e-12
        ))
    else:
        alignment = 0.0
    return {
        "mean_distance_to_toolpath_mm": float(toolpath_error.mean()),
        "mean_source_step_mm": float(step_norms.mean()) if len(step_norms) else 0.0,
        "estimated_track_length_mm": path_length,
        "toolpath_length_mm": toolpath_length,
        "source_to_toolpath_length_ratio": float(path_length / (toolpath_length + 1e-9)),
        "mean_step_alignment_with_toolpath": alignment,
    }


def generate_track_study(config: SimulationConfig, seed: int = 123,
                         tracks_per_class: int = 4, stages: int = 5
                         ) -> tuple[list[dict], dict[str, float], dict]:
    """Generate tool-contact and slowly evolving internal-source trajectories."""
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    representative: dict[str, object] = {}
    for label in ("tool_contact_track", "internal_crack_track"):
        for track_id in range(tracks_per_class):
            progresses = np.linspace(5.0, config.length_mm - 5.0, stages)
            estimated_points, actual_points, tool_points = [], [], []
            for stage_idx, progress in enumerate(progresses):
                base = RemainingStock(length_mm=config.length_mm, width_mm=config.width_mm,
                    height_mm=config.height_mm, nx=config.nx, ny=config.ny, nz=config.nz)
                stock, tool_position = make_toolpath_stage(float(progress), base)
                tool_points.append(tool_position)
                if label == "tool_contact_track":
                    source = tool_position + rng.normal(0.0, [0.35, 0.25, 0.25], size=3)
                    source[0] = np.clip(source[0], 1, config.length_mm - 1)
                    source[1] = np.clip(source[1], 1, config.width_mm - 1)
                    source[2] = np.clip(source[2], 1, config.height_mm - 1)
                    event_class = "tool_contact"
                else:
                    if stage_idx == 0:
                        crack_source = np.array([
                            rng.uniform(6.0, 34.0), rng.uniform(4.0, 9.0), rng.uniform(2.0, 7.5)
                        ])
                    else:
                        crack_source = crack_source + np.array([
                            rng.uniform(0.05, 0.45), rng.uniform(-0.12, 0.12), rng.uniform(-0.08, 0.12)
                        ])
                        crack_source[0] = min(crack_source[0], config.length_mm - 2.0)
                    source = crack_source.copy()
                    event_class = "internal_crack"
                waveform, _ = simulate_multichannel_event(source, event_class, stock, config, rng)
                arrivals = estimate_arrival_samples(waveform, config.sample_rate_hz)
                estimate, _ = localise_from_arrivals(arrivals, stock, config, grid_shape=(7, 5, 3))
                actual_points.append(source)
                estimated_points.append(estimate)
            actual_arr = np.asarray(actual_points)
            estimated_arr = np.asarray(estimated_points)
            smooth_arr = _smooth_track(estimated_arr)
            tool_arr = np.asarray(tool_points)
            feats = _track_features(smooth_arr, tool_arr)
            # Transparent heuristic: moving tool-contact sources follow toolpath;
            # internal-source trajectories are comparatively stationary.
            tool_score = feats["mean_distance_to_toolpath_mm"]
            internal_score = feats["mean_source_step_mm"] + 0.35 * feats["mean_distance_to_toolpath_mm"]
            predicted = "tool_contact_track" if tool_score < internal_score else "internal_crack_track"
            record = {
                "track_id": f"{label}_{track_id}", "true_track_class": label,
                "predicted_track_class": predicted, "heuristic_correct": predicted == label,
                **feats, "actual_source_track_mm": actual_arr.tolist(),
                "estimated_source_track_mm": estimated_arr.tolist(),
                "smoothed_source_track_mm": smooth_arr.tolist(),
                "toolpath_track_mm": tool_arr.tolist(),
            }
            records.append(record)
            if track_id == 0:
                representative[label] = record
    accuracy = float(np.mean([r["heuristic_correct"] for r in records]))
    by_class = {}
    for label in ("tool_contact_track", "internal_crack_track"):
        rows = [r for r in records if r["true_track_class"] == label]
        by_class[label] = {
            "count": len(rows),
            "mean_distance_to_toolpath_mm": float(np.mean([r["mean_distance_to_toolpath_mm"] for r in rows])),
            "mean_source_step_mm": float(np.mean([r["mean_source_step_mm"] for r in rows])),
        }
    summary = {"tracks_per_class": tracks_per_class, "stages_per_track": stages,
        "heuristic_track_attribution_accuracy": accuracy, "class_summary": by_class,
        "evidence_type": "synthetic trajectory simulation"}
    return records, summary, representative
