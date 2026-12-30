"""Version-2 synthetic-only experiment pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from .acoustics import simulate_multichannel_event
from .classification import train_and_evaluate
from .config import EVENT_CLASSES, SimulationConfig
from .dataset import generate_dataset, make_toolpath_stage
from .features import extract_features
from .geometry import RemainingStock
from .regression import train_localisation_regressors
from .robustness_v2 import run_localisation_robustness, run_trajectory_robustness
from .track_attribution import classify_trajectory_source
from .waveform_inversion import localise_waveforms, score_dual_hypothesis


def _stock(config: SimulationConfig) -> RemainingStock:
    return RemainingStock(length_mm=config.length_mm, width_mm=config.width_mm,
        height_mm=config.height_mm, nx=config.nx, ny=config.ny, nz=config.nz)


def _plot_results(signals, metadata, classifier_metrics, comparison, localisation_rows,
                  localisation_predictions, track_records, robustness_dir, out):
    figdir = out / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    time_us = SimulationConfig().time_s * 1e6
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label in EVENT_CLASSES:
        idx = int(metadata.index[metadata.event_class == label][0])
        ax.plot(time_us, signals[idx, 0], label=label, linewidth=1)
    ax.set(xlabel="Time (µs)", ylabel="Amplitude (a.u.)", title="Synthetic AE waveform examples")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(figdir / "01_waveforms.png", dpi=180); plt.close(fig)

    idx = int(metadata.index[metadata.event_class == "internal_crack"][0])
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.specgram(signals[idx, 0], NFFT=128, Fs=SimulationConfig().sample_rate_hz, noverlap=96)
    ax.set(xlabel="Time (s)", ylabel="Frequency (Hz)", title="Synthetic crack-like event spectrogram")
    fig.tight_layout(); fig.savefig(figdir / "02_spectrogram.png", dpi=180); plt.close(fig)

    best = max((k for k in classifier_metrics if not k.startswith("_")),
               key=lambda k: classifier_metrics[k]["macro_f1"])
    cm = np.asarray(classifier_metrics[best]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=EVENT_CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Synthetic test confusion matrix — {best}")
    fig.tight_layout(); fig.savefig(figdir / "03_confusion_matrix.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(comparison.model, comparison.macro_f1)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Macro F1")
    ax.set_title("Classifier comparison on held-out synthetic events")
    ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(figdir / "04_classifier_comparison.png", dpi=180); plt.close(fig)

    if localisation_rows:
        actual = np.asarray([r["actual_mm"] for r in localisation_rows])
        predicted = np.asarray([r["predicted_mm"] for r in localisation_rows])
        errors = np.asarray([r["error_mm"] for r in localisation_rows])
        fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
        ax.scatter(actual[:, 0], actual[:, 1], actual[:, 2], label="Known simulated source")
        ax.scatter(predicted[:, 0], predicted[:, 1], predicted[:, 2], marker="^", label="Estimated")
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title="3D synthetic source localisation")
        ax.legend(); fig.tight_layout(); fig.savefig(figdir / "05_3d_localisation.png", dpi=180); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.hist(errors, bins=12, edgecolor="black")
        ax.set(xlabel="3D error (mm)", ylabel="Event count", title="Waveform-coherence localisation error")
        ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(figdir / "06_localisation_error.png", dpi=180); plt.close(fig)
        static_errors = np.asarray([r["static_geometry_error_mm"] for r in localisation_rows])
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.boxplot([static_errors, errors], tick_labels=["Initial stock", "Updated stock"])
        ax.set(ylabel="3D localisation error (mm)", title="Remaining-stock geometry ablation")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout(); fig.savefig(figdir / "07_geometry_ablation.png", dpi=180); plt.close(fig)
        tool_scores = [r["dual"]["tool_contact_coherence"] for r in localisation_rows]
        crack_scores = [r["dual"]["internal_source_coherence"] for r in localisation_rows]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.boxplot([tool_scores, crack_scores], tick_labels=["Tool-contact", "Internal-source"])
        ax.set(ylabel="Median channel coherence", title="Dual-hypothesis waveform fit")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout(); fig.savefig(figdir / "08_dual_hypothesis.png", dpi=180); plt.close(fig)
        margins = [r["dual"]["internal_minus_tool_margin"] for r in localisation_rows]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.hist(margins, bins=12, edgecolor="black")
        ax.axvline(0.03, linestyle="--"); ax.axvline(-0.03, linestyle="--")
        ax.set(xlabel="Internal minus tool coherence", ylabel="Event count", title="Source-hypothesis decision margins")
        fig.tight_layout(); fig.savefig(figdir / "09_hypothesis_margins.png", dpi=180); plt.close(fig)

    if track_records:
        selected = {}
        for record in track_records:
            selected.setdefault(record["true_class"], record)
        fig = plt.figure(figsize=(8.5, 6)); ax = fig.add_subplot(111, projection="3d")
        for label, record in selected.items():
            true = np.asarray(record["actual_track_mm"])
            estimate = np.asarray(record["estimated_track_mm"])
            smooth = np.asarray(record["smoothed_track_mm"])
            path = np.asarray(record["toolpath_mm"])
            ax.plot(path[:, 0], path[:, 1], path[:, 2], linestyle="--", label=f"path {label}")
            ax.plot(true[:, 0], true[:, 1], true[:, 2], marker="o", label=f"true {label}")
            ax.plot(smooth[:, 0], smooth[:, 1], smooth[:, 2], marker="^", label=f"smoothed {label}")
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title="Temporal synthetic source tracks")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figdir / "10_temporal_tracks.png", dpi=180); plt.close(fig)
    for source, name in ((robustness_dir / "localisation_robustness.png", "11_localisation_robustness.png"),
                         (robustness_dir / "trajectory_robustness.png", "12_trajectory_robustness.png")):
        if source.exists():
            import shutil
            shutil.copy2(source, figdir / name)
    return sorted(str(p) for p in figdir.glob("*.png"))


def run_experiment(n_samples: int = 900, output_dir: str | Path = "research_outputs_v2",
                   seed: int = 42, localisation_samples: int = 12) -> dict:
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    config = SimulationConfig(seed=seed)
    signals, metadata, arrival_labels = generate_dataset(n_samples, config, seed)
    features, feature_names = extract_features(signals, config.sample_rate_hz)
    labels = metadata["class_id"].to_numpy(int)
    tool_context = metadata[["toolpath_x_mm", "toolpath_y_mm", "toolpath_z_mm",
                             "stock_removed_progress_mm"]].to_numpy(float)
    conditioned = np.column_stack([features, tool_context])
    ae_comparison, _, _ = train_and_evaluate(features, labels, seed)
    comparison, classifier_metrics, event_models = train_and_evaluate(conditioned, labels, seed, out)
    ablation = {"AE_only": ae_comparison.to_dict(orient="records"),
                "AE_plus_toolpath_context": comparison.to_dict(orient="records")}
    localisation_model_metrics, _, localisation_predictions = train_localisation_regressors(
        features, metadata, out, seed
    )
    np.savez_compressed(out / "synthetic_ae_dataset.npz", signals=signals,
        arrival_times_s=arrival_labels, features=features, conditioned_features=conditioned, labels=labels)
    metadata.to_csv(out / "synthetic_event_metadata.csv", index=False)
    comparison.to_csv(out / "classifier_comparison.csv", index=False)
    (out / "classifier_metrics.json").write_text(json.dumps(classifier_metrics, indent=2))
    (out / "toolpath_ablation.json").write_text(json.dumps(ablation, indent=2))
    (out / "localisation_model_metrics.json").write_text(json.dumps(localisation_model_metrics, indent=2))
    (out / "localisation_model_predictions.json").write_text(json.dumps(localisation_predictions, indent=2))

    rng = np.random.default_rng(seed + 31)
    crack_ids = metadata.index[metadata.event_class == "internal_crack"].to_numpy()
    selected = rng.choice(crack_ids, size=min(localisation_samples, len(crack_ids)), replace=False)
    localisation_rows = []
    for event_id in selected:
        row = metadata.iloc[int(event_id)]
        stock, tool = make_toolpath_stage(float(row.toolpath_progress_x_mm), _stock(config))
        predicted, loss, details = localise_waveforms(
            signals[int(event_id)], stock, config, grid_shape=(9, 7, 5),
            exclude_center_mm=tool, exclude_radius_mm=4.0, refine=True,
        )
        dual = score_dual_hypothesis(signals[int(event_id)], tool, predicted, stock, config)
        initial_stock = _stock(config)
        static_predicted, static_loss, _ = localise_waveforms(
            signals[int(event_id)], initial_stock, config, grid_shape=(9, 7, 5),
            exclude_center_mm=tool, exclude_radius_mm=4.0, refine=True,
        )
        actual = np.array([row.source_x_mm, row.source_y_mm, row.source_z_mm], dtype=float)
        localisation_rows.append({
            "event_id": int(event_id), "actual_mm": actual.tolist(),
            "predicted_mm": predicted.tolist(), "error_mm": float(np.linalg.norm(predicted - actual)),
            "coherence_loss": loss, "details": details, "dual": dual,
            "static_geometry_error_mm": float(np.linalg.norm(static_predicted - actual)),
            "static_coherence_loss": static_loss,
        })
    (out / "localisation_results.json").write_text(json.dumps(localisation_rows, indent=2))

    track_records = []
    for label in ("tool_contact_track", "internal_crack_track"):
        for track_id in range(4):
            progress_values = np.linspace(5, config.length_mm - 5, 5)
            tool_points, actual_points, estimated_points = [], [], []
            crack_source = np.array([rng.uniform(6, 34), rng.uniform(4, 9), rng.uniform(2, 7.5)])
            for stage_no, progress in enumerate(progress_values):
                stock, tool = make_toolpath_stage(float(progress), _stock(config))
                if label == "tool_contact_track":
                    source = tool + rng.normal(0.0, [0.45, 0.35, 0.3])
                    source = np.clip(source, [1, 1, 1], [39, 29, 9])
                    event_class = "tool_contact"
                    exclude_center, exclude_radius = None, 0.0
                else:
                    if stage_no:
                        crack_source += rng.normal(0.0, [0.25, 0.12, 0.1])
                        crack_source = np.clip(crack_source, [2, 2, 1], [38, 28, 9])
                    source = crack_source.copy()
                    event_class = "internal_crack"
                    exclude_center, exclude_radius = tool, 4.0
                waveform, _ = simulate_multichannel_event(source, event_class, stock, config, rng)
                estimate, _, _ = localise_waveforms(
                    waveform, stock, config, grid_shape=(7, 5, 3),
                    exclude_center_mm=exclude_center, exclude_radius_mm=exclude_radius, refine=False,
                )
                tool_points.append(tool); actual_points.append(source); estimated_points.append(estimate)
            estimated = np.asarray(estimated_points); tool_array = np.asarray(tool_points)
            attribution = classify_trajectory_source(
                estimated, tool_array, measurement_std_mm=2.0,
                contact_offset_std_mm=0.8, internal_step_std_mm=0.55,
            )
            track_records.append({
                "track_id": f"{label}_{track_id}", "true_class": label,
                "decision": attribution["decision"],
                "correct": attribution["decision"] == label,
                "confidence_score": attribution["confidence_score"],
                "actual_track_mm": np.asarray(actual_points).tolist(),
                "estimated_track_mm": estimated.tolist(),
                "smoothed_track_mm": attribution["smoothed_internal_track_mm"],
                "toolpath_mm": tool_array.tolist(),
                "normalised_model_scores": attribution["normalised_model_scores"],
            })
    decided = [r for r in track_records if r["decision"] != "ambiguous"]
    track_summary = {
        "tracks_per_class": 4, "stages_per_track": 5,
        "accuracy_on_decided_tracks": float(np.mean([r["correct"] for r in decided])) if decided else None,
        "decision_coverage": len(decided) / len(track_records),
        "ambiguous_tracks": len(track_records) - len(decided),
        "evidence_type": "synthetic-only trajectory simulation",
    }
    (out / "temporal_tracking_results.json").write_text(
        json.dumps({"summary": track_summary, "tracks": track_records}, indent=2)
    )
    robustness_dir = out / "robustness"
    localisation_robustness = run_localisation_robustness(config, robustness_dir, seed + 812, 4)
    trajectory_robustness = run_trajectory_robustness(robustness_dir, seed + 913, 15, 7)
    figures = _plot_results(signals, metadata, classifier_metrics, comparison,
        localisation_rows, localisation_predictions, track_records, robustness_dir, out)

    summary = {
        "study_type": "synthetic-only computational simulation",
        "seed": seed, "n_samples": n_samples,
        "class_counts": metadata.event_class.value_counts().to_dict(),
        "best_classifier": comparison.iloc[0].to_dict(),
        "localisation_count": len(localisation_rows),
        "waveform_localisation_mean_error_mm": float(np.mean([r["error_mm"] for r in localisation_rows])),
        "waveform_localisation_median_error_mm": float(np.median([r["error_mm"] for r in localisation_rows])),
        "static_geometry_mean_error_mm": float(np.mean([r["static_geometry_error_mm"] for r in localisation_rows])),
        "dual_hypothesis_counts": {d: sum(r["dual"]["decision"] == d for r in localisation_rows)
                                   for d in sorted({r["dual"]["decision"] for r in localisation_rows})},
        "temporal_tracking": track_summary,
        "localisation_robustness": localisation_robustness,
        "trajectory_robustness": trajectory_robustness,
        "synthetic_ml_localisation_metrics": localisation_model_metrics,
        "figures": figures,
        "limitations": [
            "Every waveform, event label, coordinate, and trajectory is synthetic.",
            "The acoustic forward model is a simplified ray/attenuation surrogate, not validated elastic-wave FEM.",
            "The source generator and inverse solver share propagation assumptions (inverse-crime risk).",
            "The internal-source exclusion zone is a synthetic prior that has not been physically validated.",
            "Trajectory robustness uses idealised coordinates with injected Gaussian noise, not AE-derived real trajectories.",
            "No physical milling, sensor acquisition, micro-CT/SEM validation, or hardware prototype was performed.",
        ],
    }
    (out / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "results_report.md").write_text(
        "# Synthetic-only computational results\n\n"
        "**Evidence boundary:** all signals and labels are simulated. Metrics describe the model inside its simulator, not real zirconia milling performance.\n\n"
        f"- Synthetic events: {n_samples}\n"
        f"- Best classifier: {comparison.iloc[0]['model']} (macro-F1 {comparison.iloc[0]['macro_f1']:.4f})\n"
        f"- Waveform localisation mean/median error: {summary['waveform_localisation_mean_error_mm']:.3f} / {summary['waveform_localisation_median_error_mm']:.3f} mm\n"
        f"- Temporal attribution accuracy on decided tracks: {track_summary['accuracy_on_decided_tracks']} (coverage {track_summary['decision_coverage']:.2f})\n\n"
        "See experiment_summary.json, localisation_results.json, robustness CSV files, and figures for complete details.\n\n"
        "## Limitations\n\n" + "\n".join(f"- {x}" for x in summary["limitations"]) + "\n"
    )
    return summary
