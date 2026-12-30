"""Synthetic robustness studies for v2 localisation and trajectory attribution."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import SimulationConfig
from .dataset import generate_dataset, make_toolpath_stage
from .geometry import RemainingStock
from .track_attribution import classify_trajectory_source
from .waveform_inversion import localise_waveforms


def _stock(config: SimulationConfig) -> RemainingStock:
    return RemainingStock(length_mm=config.length_mm, width_mm=config.width_mm,
        height_mm=config.height_mm, nx=config.nx, ny=config.ny, nz=config.nz)


def run_localisation_robustness(config: SimulationConfig, output: str | Path,
                                seed: int = 812, events_per_case: int = 4) -> dict:
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    cases = [
        ("nominal", {}, None, False),
        ("wave_speed_minus_8pct", {"wave_speed_mm_s": config.wave_speed_mm_s * 0.92}, None, False),
        ("wave_speed_plus_8pct", {"wave_speed_mm_s": config.wave_speed_mm_s * 1.08}, None, False),
        ("noise_2_5x", {"noise_std": config.noise_std * 2.5}, None, False),
        ("attenuation_2x", {"attenuation_per_mm": config.attenuation_per_mm * 2}, None, False),
        ("one_sensor_dropout", {}, (0, 1, 3, 4), False),
        ("stale_geometry", {}, None, True),
    ]
    rows = []
    for case_index, (name, overrides, sensor_ids, stale) in enumerate(cases):
        sensor_positions = config.sensor_positions_mm if sensor_ids is None else tuple(
            config.sensor_positions_mm[i] for i in sensor_ids
        )
        gen_config = replace(config, sensor_positions_mm=sensor_positions, **overrides)
        inverse_config = replace(config, sensor_positions_mm=sensor_positions)
        signals, metadata, _ = generate_dataset(max(90, events_per_case * 9), gen_config, seed + case_index)
        crack_ids = metadata.index[metadata.event_class == "internal_crack"].to_numpy()[:events_per_case]
        for event_id in crack_ids:
            row = metadata.iloc[int(event_id)]
            stage_stock, tool = make_toolpath_stage(float(row.toolpath_progress_x_mm), _stock(gen_config))
            inverse_stock = _stock(gen_config) if stale else stage_stock
            predicted, loss, details = localise_waveforms(
                signals[int(event_id)], inverse_stock, inverse_config,
                grid_shape=(9, 7, 5), refine=True,
                exclude_center_mm=tool, exclude_radius_mm=4.0,
            )
            truth = np.array([row.source_x_mm, row.source_y_mm, row.source_z_mm], dtype=float)
            rows.append({
                "scenario": name, "event_id": int(event_id),
                "localisation_error_mm": float(np.linalg.norm(predicted - truth)),
                "coherence_loss": loss, "active_sensor_count": len(details["active_sensor_indices"]),
                "true_wave_speed_mm_s": gen_config.wave_speed_mm_s,
                "inverse_wave_speed_mm_s": inverse_config.wave_speed_mm_s,
                "true_noise_std": gen_config.noise_std,
                "true_attenuation_per_mm": gen_config.attenuation_per_mm,
                "geometry_used": "initial" if stale else "updated",
                "simulation_only": True,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "localisation_robustness.csv", index=False)
    grouped = df.groupby("scenario").agg(
        events=("event_id", "count"),
        mean_error_mm=("localisation_error_mm", "mean"),
        median_error_mm=("localisation_error_mm", "median"),
        p90_error_mm=("localisation_error_mm", lambda x: float(np.percentile(x, 90))),
    ).reset_index()
    summary = {
        "evidence_type": "synthetic-only sensitivity analysis",
        "seed": seed, "events_per_case": events_per_case,
        "cases": grouped.to_dict(orient="records"),
        "limitations": [
            "All waveforms and labels are synthetic.",
            "Perturbations are applied inside the simplified forward generator.",
            "The acoustic model is a ray/attenuation surrogate, not validated FEM.",
            "The source exclusion radius is a synthetic prior, not a measured physical threshold.",
        ],
    }
    (out / "localisation_robustness.json").write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(grouped.scenario, grouped.mean_error_mm)
    ax.set_ylabel("Mean 3D localisation error (mm)")
    ax.set_title("Synthetic localisation sensitivity")
    ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(out / "localisation_robustness.png", dpi=180); plt.close(fig)
    return summary


def run_trajectory_robustness(output: str | Path, seed: int = 913,
                              tracks_per_class: int = 15, stages: int = 7) -> dict:
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for noise in (0.5, 1.0, 2.0, 3.5):
        for drift in (0.25, 0.75, 1.5, 2.5):
            toolpath = np.column_stack([
                np.linspace(4, 36, stages), np.full(stages, 15.0), np.full(stages, 6.0)
            ])
            for label in ("tool_contact_track", "internal_crack_track"):
                for track_no in range(tracks_per_class):
                    if label == "tool_contact_track":
                        true_track = toolpath + rng.normal(0.0, 0.65, 3)
                    else:
                        true_track = np.zeros((stages, 3))
                        true_track[0] = [rng.uniform(5, 35), rng.uniform(3, 12), rng.uniform(1, 9)]
                        for t in range(1, stages):
                            true_track[t] = true_track[t - 1] + rng.normal(0.0, drift, 3)
                            true_track[t] = np.clip(true_track[t], [1, 1, 0.5], [39, 29, 9.5])
                    observed = true_track + rng.normal(0.0, noise, true_track.shape)
                    result = classify_trajectory_source(
                        observed, toolpath, measurement_std_mm=noise,
                        contact_offset_std_mm=0.75, internal_step_std_mm=drift,
                    )
                    rows.append({
                        "noise_mm": noise, "internal_drift_mm": drift,
                        "true_class": label, "decision": result["decision"],
                        "correct": result["decision"] == label,
                        "ambiguous": result["decision"] == "ambiguous",
                    })
    df = pd.DataFrame(rows); df.to_csv(out / "trajectory_robustness.csv", index=False)
    summaries = []
    for (noise, drift), group in df.groupby(["noise_mm", "internal_drift_mm"]):
        decided = group[~group.ambiguous]
        summaries.append({
            "noise_mm": float(noise), "internal_drift_mm": float(drift),
            "accuracy_on_decided": float(decided.correct.mean()) if len(decided) else None,
            "coverage": float(len(decided) / len(group)),
            "tracks": int(len(group)),
        })
    summary = {
        "evidence_type": "synthetic trajectory-noise sensitivity analysis",
        "seed": seed, "tracks_per_class_per_case": tracks_per_class, "stages": stages,
        "cases": summaries,
        "limitations": [
            "Tracks are generated directly with injected Gaussian coordinate noise.",
            "This does not reproduce AE-derived localisation error or real crack-growth kinetics.",
            "Normalised likelihood scores are not calibrated probabilities.",
        ],
    }
    (out / "trajectory_robustness.json").write_text(json.dumps(summary, indent=2))
    pivot = pd.DataFrame(summaries).pivot(index="noise_mm", columns="internal_drift_mm", values="accuracy_on_decided")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    image = ax.imshow(pivot.to_numpy(), vmin=0, vmax=1, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(pivot.columns)), [str(v) for v in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)), [str(v) for v in pivot.index])
    ax.set_xlabel("Internal-source drift SD (mm/stage)")
    ax.set_ylabel("Coordinate observation noise SD (mm)")
    ax.set_title("Synthetic trajectory attribution robustness")
    fig.colorbar(image, ax=ax, label="Accuracy among decided tracks")
    fig.tight_layout(); fig.savefig(out / "trajectory_robustness.png", dpi=180); plt.close(fig)
    return summary
