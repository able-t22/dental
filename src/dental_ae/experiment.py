"""End-to-end synthetic-only experiment runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .classification import train_and_evaluate
from .config import SimulationConfig
from .dataset import generate_dataset, make_toolpath_stage
from .features import extract_features
from .geometry import RemainingStock
from .localisation import dual_hypothesis_score, estimate_arrival_samples, localise_from_arrivals
from .regression import train_localisation_regressors
from .tracking import generate_track_study
from .visualisation import make_figures


def run_experiment(n_samples: int = 1800, output_dir: str | Path = "outputs",
                   seed: int = 42, localisation_samples: int = 60) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = SimulationConfig(seed=seed)
    signals, metadata, arrival_labels = generate_dataset(n_samples, config, seed)
    ae_features, feature_names = extract_features(signals, config.sample_rate_hz)
    labels = metadata["class_id"].to_numpy(dtype=int)
    tool_context = metadata[[
        "toolpath_x_mm", "toolpath_y_mm", "toolpath_z_mm", "stock_removed_progress_mm"
    ]].to_numpy(dtype=np.float32)
    conditioned_features = np.column_stack([ae_features, tool_context])
    conditioned_feature_names = feature_names + [
        "toolpath_x_mm", "toolpath_y_mm", "toolpath_z_mm", "stock_removed_progress_mm"
    ]
    ae_only_comparison, _, _ = train_and_evaluate(ae_features, labels, seed)
    comparison, metrics, fitted_models = train_and_evaluate(conditioned_features, labels, seed, out)
    ablation = {
        "AE_only": ae_only_comparison.to_dict(orient="records"),
        "AE_plus_toolpath_context": comparison.to_dict(orient="records"),
        "note": "Both alternatives use the same synthetic events and stratified split seed.",
    }
    (out / "toolpath_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    localisation_metrics, _, localisation_predictions = train_localisation_regressors(
        ae_features, metadata, out, seed
    )
    (out / "localisation_model_metrics.json").write_text(
        json.dumps(localisation_metrics, indent=2), encoding="utf-8"
    )
    (out / "localisation_model_predictions.json").write_text(
        json.dumps(localisation_predictions, indent=2), encoding="utf-8"
    )

    np.savez(out / "synthetic_ae_dataset.npz", signals=signals,
             arrival_times_s=arrival_labels, ae_features=ae_features,
             conditioned_features=conditioned_features, labels=labels)
    metadata.to_csv(out / "synthetic_event_metadata.csv", index=False)
    comparison.to_csv(out / "classifier_comparison.csv", index=False)
    (out / "classifier_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "feature_names.json").write_text(
        json.dumps(conditioned_feature_names, indent=2), encoding="utf-8"
    )

    rng = np.random.default_rng(seed + 19)
    crack_indices = metadata.index[metadata.event_class == "internal_crack"].to_numpy()
    chosen = rng.choice(crack_indices, size=min(localisation_samples, len(crack_indices)), replace=False)
    localisation_rows: list[dict] = []
    for idx in chosen:
        row = metadata.iloc[int(idx)]
        progress = float(row.toolpath_progress_x_mm)
        stock, tool_position = make_toolpath_stage(progress, RemainingStock(
            length_mm=config.length_mm, width_mm=config.width_mm, height_mm=config.height_mm,
            nx=config.nx, ny=config.ny, nz=config.nz,
        ))
        arrivals = estimate_arrival_samples(signals[int(idx)], config.sample_rate_hz)
        predicted, residual_us = localise_from_arrivals(arrivals, stock, config, grid_shape=(9, 7, 4))
        actual = np.array([row.source_x_mm, row.source_y_mm, row.source_z_mm], dtype=float)
        static_stock = RemainingStock(
            length_mm=config.length_mm, width_mm=config.width_mm, height_mm=config.height_mm,
            nx=config.nx, ny=config.ny, nz=config.nz,
        )
        static_predicted, static_residual_us = localise_from_arrivals(
            arrivals, static_stock, config, grid_shape=(9, 7, 4)
        )
        dual = dual_hypothesis_score(
            arrivals, tool_position, stock, config, internal_result=(predicted, residual_us)
        )
        localisation_rows.append({
            "event_id": int(idx), "actual_mm": actual.tolist(),
            "predicted_mm": predicted.tolist(),
            "error_mm": float(np.linalg.norm(predicted - actual)),
            "static_geometry_predicted_mm": static_predicted.tolist(),
            "static_geometry_error_mm": float(np.linalg.norm(static_predicted - actual)),
            "arrival_fit_residual_us": residual_us,
            "static_geometry_residual_us": static_residual_us, **dual,
        })
    (out / "localisation_results.json").write_text(
        json.dumps(localisation_rows, indent=2), encoding="utf-8"
    )

    track_records, track_summary, representative_tracks = generate_track_study(
        config, seed + 101, tracks_per_class=4, stages=5
    )
    (out / "temporal_tracking_results.json").write_text(
        json.dumps({"summary": track_summary, "tracks": track_records}, indent=2),
        encoding="utf-8",
    )
    figure_files = make_figures(
        signals, metadata, conditioned_features, labels, metrics, fitted_models,
        localisation_rows, config, out / "figures", localisation_predictions,
        representative_tracks, ablation,
    )
    report = {
        "study_type": "synthetic-only computational simulation",
        "seed": seed, "n_samples": n_samples,
        "class_counts": metadata.event_class.value_counts().to_dict(),
        "best_classifier_by_macro_f1": comparison.iloc[0].to_dict(),
        "localisation_sample_count": len(localisation_rows),
        "physics_tdoa_mean_localisation_error_mm": float(np.mean([r["error_mm"] for r in localisation_rows]))
            if localisation_rows else None,
        "physics_tdoa_median_localisation_error_mm": float(np.median([r["error_mm"] for r in localisation_rows]))
            if localisation_rows else None,
        "static_geometry_mean_localisation_error_mm": float(np.mean([
            r["static_geometry_error_mm"] for r in localisation_rows
        ])) if localisation_rows else None,
        "toolpath_context_ablation": ablation,
        "temporal_tracking_summary": track_summary,
        "synthetic_ml_localisation_metrics": localisation_metrics,
        "mean_internal_minus_tool_residual_margin_us": float(np.mean([
            r["residual_margin_us"] for r in localisation_rows
        ])) if localisation_rows else None,
        "figure_files": figure_files,
        "limitations": [
            "All AE signals and source labels are synthetic.",
            "The propagation model is a simplified ray/attenuation approximation.",
            "The localisation inversion uses the same forward assumptions as the generator.",
            "Results do not demonstrate real-world zirconia crack detection or physical hardware performance.",
        ],
    }
    (out / "experiment_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
