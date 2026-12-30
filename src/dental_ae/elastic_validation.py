"""Synthetic cross-condition validation for the vector-elastodynamic model.

All waveforms and labels are simulated. Tree ensemble spread is a heuristic
sensitivity statistic, not calibrated predictive uncertainty.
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import EVENT_CLASSES
from .elastic_fdtd import ElasticConfig, extract_elastic_features, generate_elastic_dataset


def domain_configs(seed: int = 2026):
    base = ElasticConfig(seed=seed)
    return [
        ("reference_3ytzp", "Reference 3Y-TZP parameter set", base),
        ("lower_modulus_material", "Young's modulus -10%, density +2%, nu 0.325",
         replace(base, zirconia_young_modulus_pa=0.90*base.zirconia_young_modulus_pa,
                 zirconia_density_kg_m3=1.02*base.zirconia_density_kg_m3,
                 zirconia_poisson_ratio=0.325)),
        ("wide_geometry", "Blank length and width +10%",
         replace(base, length_mm=1.10*base.length_mm, width_mm=1.10*base.width_mm)),
        ("compact_geometry_material_shift", "Blank XY -10%, height +20%, E +4%, density -1%, nu 0.30",
         replace(base, length_mm=0.90*base.length_mm, width_mm=0.90*base.width_mm,
                 height_mm=1.20*base.height_mm,
                 zirconia_young_modulus_pa=1.04*base.zirconia_young_modulus_pa,
                 zirconia_density_kg_m3=0.99*base.zirconia_density_kg_m3,
                 zirconia_poisson_ratio=0.30)),
    ]


def _features(signals, metadata):
    feat = extract_elastic_features(signals)
    context = metadata[["toolpath_x_norm", "toolpath_y_norm", "toolpath_z_norm"]].to_numpy(float)
    return feat, context


def _fit(datasets, seed):
    x_parts, y_parts, cx_parts, cy_parts = [], [], [], []
    counts = {}
    for name, sig, meta, _cfg in datasets:
        feat, context = _features(sig, meta)
        x_parts.append(feat)
        y_parts.append(meta.class_id.to_numpy(int))
        cracks = meta.event_class.to_numpy() == "internal_crack"
        cx_parts.append(np.column_stack((feat[cracks], context[cracks])))
        cy_parts.append(meta.loc[cracks, ["source_x_norm", "source_y_norm", "source_z_norm"]].to_numpy(float))
        counts[name] = int(len(meta))
    classifier = RandomForestClassifier(
        n_estimators=140, min_samples_leaf=1, max_features="sqrt",
        class_weight="balanced", random_state=seed, n_jobs=1)
    regressor = ExtraTreesRegressor(
        n_estimators=100, min_samples_leaf=1, max_features=0.9,
        random_state=seed, n_jobs=1)
    classifier.fit(np.vstack(x_parts), np.concatenate(y_parts))
    regressor.fit(np.vstack(cx_parts), np.vstack(cy_parts))
    return classifier, regressor, counts


def _evaluate(classifier, regressor, signals, metadata, cfg):
    features, context = _features(signals, metadata)
    y_true = metadata.class_id.to_numpy(int)
    y_pred = classifier.predict(features)
    classification = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(EVENT_CLASSES)))).tolist(),
        "test_events": int(len(y_true)),
    }
    crack = metadata.event_class.to_numpy() == "internal_crack"
    x_crack = np.column_stack((features[crack], context[crack]))
    truth_norm = metadata.loc[crack, ["source_x_norm", "source_y_norm", "source_z_norm"]].to_numpy(float)
    dims = np.asarray([cfg.length_mm, cfg.width_mm, cfg.height_mm], dtype=float)
    pred_norm = regressor.predict(x_crack)
    pred_mm, truth_mm = pred_norm*dims, truth_norm*dims
    error = np.linalg.norm(pred_mm-truth_mm, axis=1)
    tree_preds = np.stack([tree.predict(x_crack) for tree in regressor.estimators_])
    q05, q95 = np.quantile(tree_preds, .05, axis=0), np.quantile(tree_preds, .95, axis=0)
    coverage = np.mean((truth_norm >= q05) & (truth_norm <= q95), axis=0)
    joint = np.mean(np.all((truth_norm >= q05) & (truth_norm <= q95), axis=1))
    spread_mm = np.mean(np.std(tree_preds, axis=0)*dims, axis=0)
    width_mm = np.mean((q95-q05)*dims, axis=0)
    localisation = {
        "test_crack_events": int(len(error)),
        "mean_euclidean_error_mm": float(np.mean(error)),
        "median_euclidean_error_mm": float(np.median(error)),
        "p90_euclidean_error_mm": float(np.percentile(error, 90)),
        "mean_absolute_axis_error_mm": np.mean(np.abs(pred_mm-truth_mm), axis=0).tolist(),
        "tree_spread_mean_mm_xyz": spread_mm.tolist(),
        "tree_interval_width_90pct_mm_xyz": width_mm.tolist(),
        "tree_interval_marginal_coverage_xyz": coverage.tolist(),
        "tree_interval_mean_marginal_coverage": float(np.mean(coverage)),
        "tree_interval_joint_coverage": float(joint),
        "uncertainty_warning": "Tree-to-tree quantile spread is heuristic and is not calibrated uncertainty.",
    }
    return {"classification": classification, "localisation": localisation}


def run_elastic_validation(output_dir="elastic_validation", seed=2026,
                           train_per_class=4, test_per_class=3):
    """Compare reference-only and multi-condition learning on independent test seeds."""
    if train_per_class < 2 or test_per_class < 1:
        raise ValueError("train_per_class must be >=2 and test_per_class >=1")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    domains = domain_configs(seed)
    train_sets, test_sets = [], []
    for i, (name, desc, cfg) in enumerate(domains):
        train_sig, train_meta, _ = generate_elastic_dataset(train_per_class, cfg, seed+101*i+1)
        test_sig, test_meta, _ = generate_elastic_dataset(test_per_class, cfg, seed+10001+101*i)
        train_sets.append((name, train_sig, train_meta, cfg))
        test_sets.append((name, desc, test_sig, test_meta, cfg))

    ref_clf, ref_reg, ref_counts = _fit([train_sets[0]], seed+77)
    pool_clf, pool_reg, pool_counts = _fit(train_sets, seed+88)
    rows, detail = [], {}
    for name, desc, sig, meta, cfg in test_sets:
        ref = _evaluate(ref_clf, ref_reg, sig, meta, cfg)
        pooled = _evaluate(pool_clf, pool_reg, sig, meta, cfg)
        detail[name] = {
            "description": desc,
            "material": {
                "density_kg_m3": cfg.zirconia_density_kg_m3,
                "young_modulus_gpa": cfg.zirconia_young_modulus_pa/1e9,
                "poisson_ratio": cfg.zirconia_poisson_ratio,
                "derived_p_wave_speed_m_s": cfg.p_wave_speed_m_s,
                "derived_s_wave_speed_m_s": cfg.s_wave_speed_m_s,
            },
            "geometry_mm": {"length": cfg.length_mm, "width": cfg.width_mm, "height": cfg.height_mm},
            "reference_only_model": ref,
            "pooled_multi_condition_model": pooled,
            "split": "independent training and test RNG seeds",
        }
        rows.append({
            "domain": name,
            "reference_only_macro_f1": ref["classification"]["macro_f1"],
            "pooled_macro_f1": pooled["classification"]["macro_f1"],
            "reference_only_localisation_error_mm": ref["localisation"]["mean_euclidean_error_mm"],
            "pooled_localisation_error_mm": pooled["localisation"]["mean_euclidean_error_mm"],
            "reference_only_tree_coverage": ref["localisation"]["tree_interval_mean_marginal_coverage"],
            "pooled_tree_coverage": pooled["localisation"]["tree_interval_mean_marginal_coverage"],
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"elastic_cross_condition_metrics.csv", index=False)
    cfg0 = ElasticConfig(seed=seed)
    report = {
        "evidence_type": "synthetic vector-elastodynamic cross-condition study",
        "seed": int(seed),
        "solver": "3-D heterogeneous isotropic three-component collocated-grid displacement FDTD prototype",
        "equation": "rho*u_tt = div(sigma) + f - rho*eta*u_t; sigma=lambda*tr(epsilon)*I+2*mu*epsilon",
        "material_reference": "NIST Y-TZP row at 23 C: density 6.03 g/cm3, E=211 GPa, nu=0.312; P/S speeds derived assuming isotropic elasticity.",
        "nominal_material_derived_speeds_m_s": {"P": cfg0.p_wave_speed_m_s, "S": cfg0.s_wave_speed_m_s},
        "solver_settings": {
            "grid_spacing_mm": cfg0.grid_spacing_mm, "output_sample_rate_hz": cfg0.sample_rate_hz,
            "output_samples": cfg0.n_samples, "internal_substeps_per_sample": cfg0.dt_substeps,
            "CFL": cfg0.cfl, "sensor_count": len(cfg0.sensors_mm),
        },
        "training": {"per_class_per_domain": train_per_class, "reference_only_counts": ref_counts,
                     "pooled_counts": pool_counts},
        "testing": {"per_class_per_domain": test_per_class, "domain_count": len(test_sets), "domains": detail},
        "metrics": rows,
        "limitations": [
            "All waveforms, sources, labels and material perturbations are synthetic.",
            "NIST constants are literature reference values and are not measured on the target dental blank.",
            "The model assumes an isotropic effective ceramic and omits grain-scale anisotropy, phase fractions, porosity, residual stress and transformation toughening.",
            "The grid is collocated; interface traction continuity has not been validated against a staggered-grid or FEM benchmark.",
            "Removed stock is represented by a strongly damped low-impedance solid proxy, not air or a traction-free boundary.",
            "Fixture, sensor coupling, piezoelectric response and electronics are uncalibrated proxies or omitted.",
            "The crack source is a simplified tensile moment tensor, not fracture mechanics or measured AE source radiation.",
            "Tree ensemble spread is a heuristic sensitivity diagnostic, not calibrated predictive uncertainty.",
            "No physical zirconia milling, AE acquisition, micro-CT, SEM or hardware prototype is claimed.",
            "Tiny pilot samples are for execution checks only and not meaningful accuracy estimates."
        ],
        "next_requirements": [
            "Verify homogeneous-medium P/S arrival speeds and polarisation against analytical solutions.",
            "Perform grid/time-step convergence and energy/stability checks.",
            "Compare with a validated staggered-grid elastic solver or finite-element benchmark.",
            "Measure properties of the exact zirconia blank, holder, couplant and sensors.",
            "Validate crack source signatures and localisation against physical samples with independent crack ground truth."
        ],
    }
    (out/"elastic_cross_condition_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    xs = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.bar(xs-.18, frame.reference_only_macro_f1, width=.36, label="Reference-only")
    ax.bar(xs+.18, frame.pooled_macro_f1, width=.36, label="Multi-condition")
    ax.set_xticks(xs, frame.domain, rotation=22, ha="right")
    ax.set_ylim(0,1.05); ax.set_ylabel("Macro F1")
    ax.set_title("Elastic-wave event classification across synthetic domains")
    ax.grid(axis="y", alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out/"elastic_classifier_generalisation.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.plot(xs, frame.reference_only_localisation_error_mm, "o-", label="Reference-only")
    ax.plot(xs, frame.pooled_localisation_error_mm, "s-", label="Multi-condition")
    ax.set_xticks(xs, frame.domain, rotation=22, ha="right")
    ax.set_ylabel("Mean 3-D localisation error (mm)")
    ax.set_title("Synthetic crack-source localisation under material/geometry shifts")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out/"elastic_localisation_generalisation.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.plot(xs, frame.reference_only_tree_coverage, "o-", label="Reference-only")
    ax.plot(xs, frame.pooled_tree_coverage, "s-", label="Multi-condition")
    ax.axhline(.90, linestyle="--", label="Nominal 90% marginal quantile")
    ax.set_xticks(xs, frame.domain, rotation=22, ha="right")
    ax.set_ylim(0,1.05); ax.set_ylabel("Empirical marginal axis coverage")
    ax.set_title("Heuristic tree-spread coverage diagnostic (not calibrated)")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out/"elastic_uncertainty_coverage.png", dpi=170); plt.close(fig)
    return {"evidence_type": report["evidence_type"], "metrics": rows, "limitations": report["limitations"]}
