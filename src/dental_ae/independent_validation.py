"""Cross-forward-model validation using an independent 3D scalar-acoustic FDTD surrogate.

This tests transfer between two synthetic forward models. It is not physical
experimental validation, and the FDTD model is not an elastic-wave FEM solver.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import train_test_split

from .config import EVENT_CLASSES, SimulationConfig
from .dataset import generate_dataset, make_toolpath_stage
from .fdtd_forward import FDTDConfig, generate_independent_dataset
from .features import extract_features
from .geometry import RemainingStock


def _stock(config: SimulationConfig) -> RemainingStock:
    return RemainingStock(length_mm=config.length_mm, width_mm=config.width_mm,
        height_mm=config.height_mm, nx=config.nx, ny=config.ny, nz=config.nz)


def _coordinates(metadata: pd.DataFrame) -> np.ndarray:
    return metadata[["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(float)


def run_cross_model_validation(output_dir: str | Path = "independent_validation",
                               seed: int = 2026, ray_samples: int = 900,
                               fdtd_per_class: int = 8,
                               run_waveform_inversion: bool = True) -> dict:
    """Train on the ray surrogate and test on independent FDTD-generated signals.

    Both models use the same nominal sensor coordinate/order. The FDTD test
    domains perturb speed, heterogeneity, and additive noise.
    """
    if run_waveform_inversion:
        # Lazy import lets the classifier/regression transfer experiment run
        # independently of the optional waveform-inversion evaluation.
        from .waveform_inversion import localise_waveforms

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ray_cfg = SimulationConfig(seed=seed)
    ray_signals, ray_meta, _ = generate_dataset(ray_samples, ray_cfg, seed)
    ray_features, _ = extract_features(ray_signals, ray_cfg.sample_rate_hz)
    ray_labels = ray_meta.class_id.to_numpy(int)

    x_train, x_hold, y_train, y_hold = train_test_split(
        ray_features, ray_labels, test_size=0.25, random_state=seed, stratify=ray_labels
    )
    classifier = RandomForestClassifier(
        n_estimators=220, min_samples_leaf=2, class_weight="balanced",
        random_state=seed, n_jobs=1
    )
    classifier.fit(x_train, y_train)
    ray_hold_pred = classifier.predict(x_hold)
    in_domain = {
        "accuracy": float(accuracy_score(y_hold, ray_hold_pred)),
        "macro_f1": float(f1_score(y_hold, ray_hold_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_hold, ray_hold_pred).tolist(),
        "test_events": int(len(y_hold)),
    }

    # Coordinate regressor is trained only on ray-model internal-source events.
    crack_mask = ray_meta.event_class.to_numpy() == "internal_crack"
    ray_context = ray_meta[[
        "toolpath_x_mm", "toolpath_y_mm", "toolpath_z_mm",
        "stock_removed_progress_mm"
    ]].to_numpy(float)
    x_crack = np.column_stack([ray_features[crack_mask], ray_context[crack_mask]])
    y_crack = _coordinates(ray_meta.loc[crack_mask])
    regressor = ExtraTreesRegressor(
        n_estimators=220, min_samples_leaf=2, max_features=0.9,
        random_state=seed, n_jobs=1
    )
    regressor.fit(x_crack, y_crack)

    domains = [
        ("FDTD_nominal", {}),
        ("FDTD_noise_2x", {"noise_std": 0.024}),
        ("FDTD_wave_speed_minus_8pct", {"wave_speed_mm_s": 5.8e6 * 0.92}),
        ("FDTD_heterogeneity_2x", {"heterogeneity_std": 0.036}),
    ]
    domain_rows: list[dict] = []
    detailed: dict[str, dict] = {}
    waveform_rows: list[dict] = []
    for domain_index, (domain_name, overrides) in enumerate(domains):
        fdtd_cfg = replace(FDTDConfig(seed=seed + 100 + domain_index), **overrides)
        fdtd_signals, fdtd_meta, fdtd_cfg = generate_independent_dataset(
            fdtd_per_class, seed + 100 + domain_index, fdtd_cfg
        )
        fdtd_features, _ = extract_features(fdtd_signals, fdtd_cfg.sample_rate_hz)
        y_true = fdtd_meta.class_id.to_numpy(int)
        y_pred = classifier.predict(fdtd_features)
        report = classification_report(
            y_true, y_pred, target_names=EVENT_CLASSES,
            output_dict=True, zero_division=0
        )
        cls_metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": report,
            "test_events": int(len(y_true)),
        }

        fdtd_crack_mask = fdtd_meta.event_class.to_numpy() == "internal_crack"
        fdtd_context = fdtd_meta[[
            "toolpath_x_mm", "toolpath_y_mm", "toolpath_z_mm",
            "toolpath_progress_x_mm"
        ]].to_numpy(float)
        fdtd_x_crack = np.column_stack([
            fdtd_features[fdtd_crack_mask], fdtd_context[fdtd_crack_mask]
        ])
        fdtd_y_crack = _coordinates(fdtd_meta.loc[fdtd_crack_mask])
        reg_pred = regressor.predict(fdtd_x_crack)
        reg_error = np.linalg.norm(reg_pred - fdtd_y_crack, axis=1)
        localisation_metrics = {
            "mean_euclidean_error_mm": float(np.mean(reg_error)),
            "median_euclidean_error_mm": float(np.median(reg_error)),
            "p90_euclidean_error_mm": float(np.percentile(reg_error, 90)),
            "test_crack_events": int(len(reg_error)),
        }

        if run_waveform_inversion:
            # Deliberately apply the ray inverse to independently generated
            # FDTD waveforms. Mismatch/outliers are retained as stress-test data.
            inverse_config = replace(
                ray_cfg, n_samples=fdtd_cfg.n_samples,
                sensor_positions_mm=fdtd_cfg.sensor_positions_mm
            )
            from .dataset import make_toolpath_stage
            crack_indices = np.flatnonzero(fdtd_crack_mask)[:min(4, int(fdtd_crack_mask.sum()))]
            for idx in crack_indices:
                row = fdtd_meta.iloc[int(idx)]
                stock, tool = make_toolpath_stage(
                    float(row.toolpath_progress_x_mm), _stock(ray_cfg)
                )
                predicted, coherence_loss, diagnostics = localise_waveforms(
                    fdtd_signals[int(idx)], stock, inverse_config,
                    grid_shape=(7, 5, 3), refine=False,
                    exclude_center_mm=tool, exclude_radius_mm=4.0,
                )
                truth = np.array([
                    row.source_x_mm, row.source_y_mm, row.source_z_mm
                ], dtype=float)
                waveform_rows.append({
                    "domain": domain_name, "event_id": int(row.event_id),
                    "true_mm": truth.tolist(), "predicted_mm": predicted.tolist(),
                    "error_mm": float(np.linalg.norm(predicted - truth)),
                    "coherence_loss": float(coherence_loss),
                    "active_sensors": len(diagnostics["active_sensor_indices"]),
                })

        detailed[domain_name] = {
            "classifier": cls_metrics,
            "ray_trained_coordinate_regressor_on_fdtd": localisation_metrics,
            "forward_model": "independent 3D heterogeneous scalar-acoustic FDTD",
            "fdtd_config": {
                "grid_spacing_mm": fdtd_cfg.grid_spacing_mm,
                "internal_dt_s": fdtd_cfg.dt_internal_s,
                "substeps_per_output_sample": fdtd_cfg.n_substeps_per_sample,
                "cfl_number": fdtd_cfg.cfl_number,
                "wave_speed_mm_s": fdtd_cfg.wave_speed_mm_s,
                "heterogeneity_std": fdtd_cfg.heterogeneity_std,
                "noise_std": fdtd_cfg.noise_std,
            },
        }
        domain_rows.append({
            "domain": domain_name,
            "classifier_accuracy": cls_metrics["accuracy"],
            "classifier_macro_f1": cls_metrics["macro_f1"],
            **{f"coordinate_{key}": value for key, value in localisation_metrics.items()
               if key != "test_crack_events"},
        })

    domain_df = pd.DataFrame(domain_rows)
    domain_df.to_csv(out / "cross_model_domain_metrics.csv", index=False)
    waveform_summary = ({
        "mean_error_mm": float(np.mean([r["error_mm"] for r in waveform_rows])),
        "median_error_mm": float(np.median([r["error_mm"] for r in waveform_rows])),
        "p90_error_mm": float(np.percentile([r["error_mm"] for r in waveform_rows], 90)),
        "events": len(waveform_rows),
    } if waveform_rows else None)
    result = {
        "evidence_type": "synthetic cross-forward-model validation",
        "ray_training_samples": ray_samples,
        "ray_in_domain_holdout": in_domain,
        "fdtd_samples_per_class_per_domain": fdtd_per_class,
        "domains": detailed,
        "ray_inverse_on_fdtd_waveforms": waveform_rows,
        "waveform_localisation_summary": waveform_summary,
        "limitations": [
            "Both datasets are synthetic; this is not physical experimental validation.",
            "The independent model solves a scalar acoustic wave equation, not the elastic wave equation.",
            "The FDTD model is coarse, has uniform density, and uses illustrative fixture/void properties.",
            "The classifier is trained only on the ray model and tested on an independent FDTD model.",
            "The ray inverse applied to FDTD signals is deliberately misspecified and may fail.",
            "The FDTD model and material assumptions are not calibrated against zirconia specimens.",
        ],
    }
    (out / "cross_model_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(domain_df.domain, domain_df.classifier_macro_f1)
    ax.axhline(in_domain["macro_f1"], linestyle="--", label="Ray-model held-out reference")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1")
    ax.set_title("Cross-forward-model classifier transfer (synthetic only)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "cross_model_classifier_transfer.png", dpi=180)
    plt.close(fig)

    if waveform_rows:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for domain in domain_df.domain:
            values = [row["error_mm"] for row in waveform_rows if row["domain"] == domain]
            if values:
                ax.scatter([domain] * len(values), values, alpha=0.8)
        ax.set_ylabel("3D localisation error (mm)")
        ax.set_title("Ray inverse applied to independent FDTD crack signals")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "cross_model_localisation_transfer.png", dpi=180)
        plt.close(fig)

    summary = {
        "evidence_type": "synthetic cross-forward-model validation",
        "ray_in_domain_macro_f1": in_domain["macro_f1"],
        "fdtd_domains": domain_rows,
        "waveform_localisation_summary": waveform_summary,
        "warning": "These are cross-simulator results, not real zirconia milling measurements.",
    }
    (out / "cross_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
