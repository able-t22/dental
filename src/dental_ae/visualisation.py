"""Publication-style figures for synthetic simulation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from .config import EVENT_CLASSES, SimulationConfig


def make_figures(signals: np.ndarray, metadata, features: np.ndarray, labels: np.ndarray,
                 model_metrics: dict, fitted_models: dict, localisation_rows: list[dict],
                 config: SimulationConfig, output_dir: str | Path,
                 localisation_predictions: dict | None = None,
                 representative_tracks: dict | None = None,
                 toolpath_ablation: dict | None = None) -> list[str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    t_us = config.time_s * 1e6

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for event_class in EVENT_CLASSES:
        idx = metadata.index[metadata.event_class == event_class][0]
        ax.plot(t_us, signals[idx, 0], label=event_class, linewidth=1.0)
    ax.set(title="Representative synthetic AE waveforms (sensor 1)",
           xlabel="Time (µs)", ylabel="Amplitude (a.u.)")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    path = out / "01_synthetic_waveforms.png"; fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    idx = metadata.index[metadata.event_class == "internal_crack"][0]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.specgram(signals[idx, 0], NFFT=128, Fs=config.sample_rate_hz, noverlap=96,
                scale="dB", cmap="viridis")
    ax.set(title="Synthetic internal-crack event: sensor-1 spectrogram",
           xlabel="Time (s)", ylabel="Frequency (Hz)")
    fig.tight_layout(); path = out / "02_crack_spectrogram.png"
    fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    best_name = max((k for k in model_metrics if not k.startswith("_")),
                    key=lambda k: model_metrics[k]["macro_f1"])
    cm = np.asarray(model_metrics[best_name]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.3, 5.3))
    ConfusionMatrixDisplay(cm, display_labels=EVENT_CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Synthetic test-set confusion matrix — {best_name}")
    fig.tight_layout(); path = out / "03_confusion_matrix.png"
    fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    names = [k for k in model_metrics if not k.startswith("_")]
    metric_names = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    values = np.array([[model_metrics[name][metric] for metric in metric_names] for name in names])
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.18; xloc = np.arange(len(names))
    for j, metric in enumerate(metric_names):
        ax.bar(xloc + (j - 1.5) * width, values[:, j], width, label=metric)
    ax.set_xticks(xloc, names, rotation=15, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score"); ax.set_title("Classifier comparison on held-out synthetic events")
    ax.legend(ncol=2); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
    path = out / "04_model_comparison.png"; fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    if localisation_rows:
        actual = np.array([r["actual_mm"] for r in localisation_rows])
        predicted = np.array([r["predicted_mm"] for r in localisation_rows])
        fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
        ax.scatter(actual[:, 0], actual[:, 1], actual[:, 2], label="Known simulated source", s=24)
        ax.scatter(predicted[:, 0], predicted[:, 1], predicted[:, 2], label="Estimated source", s=24, marker="^")
        for a, p in zip(actual, predicted, strict=True):
            ax.plot([a[0], p[0]], [a[1], p[1]], [a[2], p[2]], alpha=0.25)
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)",
               title="3D source localisation — synthetic events")
        ax.legend(); fig.tight_layout(); path = out / "05_3d_localisation.png"
        fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

        errors = np.array([r["error_mm"] for r in localisation_rows])
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.scatter(actual[:, 2], errors, alpha=0.65)
        ax.set(xlabel="Known simulated source depth Z (mm)", ylabel="3D localisation error (mm)",
               title="Localisation error versus simulated source depth")
        ax.grid(alpha=0.25); fig.tight_layout(); path = out / "06_localisation_error_depth.png"
        fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    if localisation_predictions:
        best_regressor = min(localisation_predictions,
            key=lambda name: float(np.mean(localisation_predictions[name]["euclidean_error_mm"])))
        actual_ml = np.asarray(localisation_predictions[best_regressor]["actual"], dtype=float)
        predicted_ml = np.asarray(localisation_predictions[best_regressor]["predicted"], dtype=float)
        errors_ml = np.asarray(localisation_predictions[best_regressor]["euclidean_error_mm"], dtype=float)
        fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
        ax.scatter(actual_ml[:, 0], actual_ml[:, 1], actual_ml[:, 2],
                   label="Known simulated source", s=28)
        ax.scatter(predicted_ml[:, 0], predicted_ml[:, 1], predicted_ml[:, 2],
                   label="ML-estimated source", s=28, marker="^")
        for a, p in zip(actual_ml, predicted_ml, strict=True):
            ax.plot([a[0], p[0]], [a[1], p[1]], [a[2], p[2]], alpha=0.25)
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)",
               title=f"ML 3D localisation — {best_regressor} (synthetic)")
        ax.legend(); fig.tight_layout(); path = out / "07_ml_3d_localisation.png"
        fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.hist(errors_ml, bins=14, edgecolor="black", alpha=0.8)
        ax.set(xlabel="3D Euclidean localisation error (mm)",
               ylabel="Number of synthetic test events",
               title=f"ML localisation error distribution — {best_regressor}")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        path = out / "08_ml_localisation_error.png"; fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    if localisation_rows:
        dyn_err = np.asarray([r["error_mm"] for r in localisation_rows], dtype=float)
        static_err = np.asarray([r["static_geometry_error_mm"] for r in localisation_rows], dtype=float)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.boxplot([static_err, dyn_err],
            tick_labels=["Initial stock geometry", "Updated remaining-stock geometry"])
        ax.set(ylabel="3D localisation error (mm)",
               title="Geometry-update ablation on synthetic crack events")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        path = out / "09_geometry_ablation.png"; fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    if toolpath_ablation:
        ae_rows = {row["model"]: row for row in toolpath_ablation["AE_only"]}
        conditioned_rows = {row["model"]: row for row in toolpath_ablation["AE_plus_toolpath_context"]}
        common = [name for name in ae_rows if name in conditioned_rows]
        xloc = np.arange(len(common)); width = 0.36
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.bar(xloc - width / 2, [ae_rows[n]["macro_f1"] for n in common], width, label="AE features only")
        ax.bar(xloc + width / 2, [conditioned_rows[n]["macro_f1"] for n in common],
               width, label="AE + toolpath context")
        ax.set_xticks(xloc, common, rotation=12, ha="right")
        ax.set_ylim(0, 1.05); ax.set_ylabel("Macro F1")
        ax.set_title("Ablation: contribution of toolpath context (synthetic test split)")
        ax.legend(); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        path = out / "11_toolpath_context_ablation.png"; fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    if localisation_rows:
        tool_res = np.asarray([r["tool_contact_residual_us"] for r in localisation_rows], dtype=float)
        internal_res = np.asarray([r["internal_source_residual_us"] for r in localisation_rows], dtype=float)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.boxplot([tool_res, internal_res],
            tick_labels=["Tool-contact hypothesis", "Internal-source hypothesis"])
        ax.set(ylabel="Relative-arrival residual (µs)",
               title="Dual-hypothesis residual comparison on simulated crack events")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        path = out / "12_dual_hypothesis_residuals.png"
        fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))

    if representative_tracks:
        fig = plt.figure(figsize=(9, 6)); ax = fig.add_subplot(111, projection="3d")
        for label, record in representative_tracks.items():
            actual = np.asarray(record["actual_source_track_mm"], dtype=float)
            estimated = np.asarray(record["estimated_source_track_mm"], dtype=float)
            smooth = np.asarray(record["smoothed_source_track_mm"], dtype=float)
            tool = np.asarray(record["toolpath_track_mm"], dtype=float)
            ax.plot(tool[:, 0], tool[:, 1], tool[:, 2], linestyle="--", alpha=0.55,
                    label=f"toolpath — {label}")
            ax.plot(actual[:, 0], actual[:, 1], actual[:, 2], marker="o", linewidth=1.8,
                    label=f"true source — {label}")
            ax.plot(smooth[:, 0], smooth[:, 1], smooth[:, 2], marker="^", linewidth=1.2,
                    label=f"smoothed estimate — {label}")
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)",
               title="Temporal source tracking across simulated milling stages")
        ax.legend(fontsize=7); fig.tight_layout()
        path = out / "10_temporal_source_tracking.png"; fig.savefig(path, dpi=180); plt.close(fig); files.append(str(path))
    return files
