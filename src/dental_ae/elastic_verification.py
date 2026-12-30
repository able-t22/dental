"""Analytical and independent staggered-grid verification for the elastic prototype.

This module verifies homogeneous isotropic P/S modes. It does not validate
heterogeneous interfaces, 3-D mode conversion, source fracture physics, or a
physical zirconia milling system.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .elastic_fdtd import ElasticConfig, ElasticWaveFDTD
from .geometry import RemainingStock


def _uniform_collocated_solver(dx_mm: float, config: ElasticConfig | None = None):
    cfg = config or ElasticConfig(
        length_mm=24.0, width_mm=6.0, height_mm=6.0,
        grid_spacing_mm=dx_mm, padding_mm=4.0,
        n_samples=8, noise_std=0.0, heterogeneity_std=0.0,
    )
    stock = RemainingStock(
        length_mm=cfg.length_mm, width_mm=cfg.width_mm, height_mm=cfg.height_mm,
        nx=25, ny=7, nz=7,
    )
    solver = ElasticWaveFDTD(stock, cfg, np.random.default_rng(1234))
    # Replace the generated fixture/void/heterogeneity with an exactly homogeneous
    # solid so the differential operator can be compared with a plane-wave solution.
    solver.rho.fill(cfg.zirconia_density_kg_m3)
    solver.lam.fill(cfg.lame_lambda_pa)
    solver.mu.fill(cfg.shear_modulus_pa)
    solver.damp.fill(0.0)
    solver.solid[:] = True
    return solver


def collocated_plane_wave_checks(
    grid_spacings_mm: tuple[float, ...] = (2.0, 1.0, 0.5),
    wavelength_mm: float = 24.0,
) -> list[dict]:
    """Check the 3-D collocated stress-divergence operator for homogeneous P/S waves."""
    if wavelength_mm <= 0 or not grid_spacings_mm:
        raise ValueError("A positive wavelength and at least one grid spacing are required")
    rows: list[dict] = []
    for dx_mm in grid_spacings_mm:
        cfg = ElasticConfig(
            length_mm=24.0, width_mm=6.0, height_mm=6.0,
            grid_spacing_mm=float(dx_mm), padding_mm=4.0,
            n_samples=8, noise_std=0.0, heterogeneity_std=0.0,
        )
        solver = _uniform_collocated_solver(dx_mm, cfg)
        x_m = solver.axes[0][:, None, None] * 1e-3
        k = 2.0 * np.pi / (wavelength_mm * 1e-3)
        phase = np.cos(k * x_m)
        dx_m = cfg.dx_m
        kh = np.sin(k * dx_m) / dx_m
        interior = (slice(2, -2), slice(2, -2), slice(2, -2))

        modes = [
            ("P", 0, cfg.p_wave_speed_m_s),
            ("S", 1, cfg.s_wave_speed_m_s),
        ]
        for mode, component, continuum_speed in modes:
            displacement = np.zeros((3,) + solver.shape, dtype=float)
            displacement[component] = phase
            acceleration = solver._div_stress(displacement) / solver.rho[None, ...]
            u = displacement[component][interior]
            a = acceleration[component][interior]
            omega_sq = -float(np.sum(u * a) / (np.sum(u * u) + 1e-30))
            if omega_sq <= 0:
                raise AssertionError(f"{mode}-mode operator produced non-positive omega^2")
            phase_speed = float(np.sqrt(omega_sq) / k)
            other = [i for i in range(3) if i != component]
            leakage = float(
                np.sqrt(sum(np.sum(acceleration[i][interior]**2) for i in other))
                / (np.sqrt(np.sum(a**2)) + 1e-30)
            )
            discrete_speed = continuum_speed * kh / k
            rows.append({
                "mode": mode,
                "grid_spacing_mm": float(dx_mm),
                "wavelength_mm": float(wavelength_mm),
                "continuum_speed_m_s": float(continuum_speed),
                "measured_operator_phase_speed_m_s": phase_speed,
                "expected_collocated_discrete_speed_m_s": float(discrete_speed),
                "relative_error_vs_continuum": abs(phase_speed / continuum_speed - 1.0),
                "relative_error_vs_discrete_symbol": abs(phase_speed / discrete_speed - 1.0),
                "cross_polarisation_leakage": leakage,
                "analytic_travel_time_20mm_us": float(20e-3 / continuum_speed * 1e6),
                "operator_travel_time_20mm_us": float(20e-3 / phase_speed * 1e6),
            })
    for mode in ("P", "S"):
        mode_rows = sorted(
            [row for row in rows if row["mode"] == mode],
            key=lambda row: row["grid_spacing_mm"],
            reverse=True,
        )
        for index, row in enumerate(mode_rows):
            row["observed_spatial_error_order"] = None
            if index > 0:
                previous = mode_rows[index - 1]
                error_ratio = previous["relative_error_vs_continuum"] / max(
                    row["relative_error_vs_continuum"], 1e-30
                )
                spacing_ratio = previous["grid_spacing_mm"] / row["grid_spacing_mm"]
                row["observed_spatial_error_order"] = float(
                    np.log(error_ratio) / np.log(spacing_ratio)
                )
    return rows


def _staggered_1d_plane_wave(mode: str, dx_mm: float, wavelength_mm: float = 24.0,
                              target_cfl: float = 0.35) -> dict:
    """Independent 1-D velocity-stress staggered-grid reference, periodic domain."""
    if mode not in {"P", "S"}:
        raise ValueError("mode must be 'P' or 'S'")
    if dx_mm <= 0 or wavelength_mm <= 0 or target_cfl <= 0 or target_cfl >= 1:
        raise ValueError("Invalid staggered-grid verification settings")

    cfg = ElasticConfig()
    rho = cfg.zirconia_density_kg_m3
    modulus = (cfg.lame_lambda_pa + 2.0 * cfg.shear_modulus_pa
               if mode == "P" else cfg.shear_modulus_pa)
    speed = float(np.sqrt(modulus / rho))
    wavelength = wavelength_mm * 1e-3
    requested_dx = dx_mm * 1e-3
    domain_length = 2.0 * wavelength
    n = int(round(domain_length / requested_dx))
    dx = domain_length / n
    x = np.arange(n) * dx
    k = 2.0 * np.pi / wavelength
    period = wavelength / speed
    stop_time = 0.25 * period
    n_steps = int(np.ceil(stop_time / (target_cfl * dx / speed)))
    dt = stop_time / n_steps

    # Stress lives at integer nodes, velocity at half nodes; periodic differences.
    displacement_initial = np.cos(k * x)
    displacement = displacement_initial.copy()
    stress = -modulus * k * np.sin(k * x)
    stress_gradient_at_faces = (np.roll(stress, -1) - stress) / dx
    velocity_minus_half = -0.5 * dt * stress_gradient_at_faces / rho

    for _ in range(n_steps):
        velocity_plus_half = velocity_minus_half + (
            dt * (np.roll(stress, -1) - stress) / (rho * dx)
        )
        # Interpolate the half-grid velocities to displacement nodes.
        displacement += 0.5 * dt * (velocity_plus_half + np.roll(velocity_plus_half, 1))
        stress += dt * modulus * (velocity_plus_half - np.roll(velocity_plus_half, 1)) / dx
        velocity_minus_half = velocity_plus_half

    # At one quarter period the exact continuum displacement is identically zero.
    error = float(np.linalg.norm(displacement) /
                  (np.linalg.norm(displacement_initial) + 1e-30))
    argument = speed * dt / dx * np.sin(0.5 * k * dx)
    if abs(argument) >= 1:
        raise AssertionError("Staggered-grid time step violates the 1-D stability bound")
    omega_discrete = 2.0 / dt * np.arcsin(argument)
    return {
        "mode": mode,
        "grid_spacing_mm": float(dx_mm),
        "points_per_wavelength": float(wavelength / dx),
        "time_steps_to_quarter_period": int(n_steps),
        "dt_ns": float(dt * 1e9),
        "one_dimensional_cfl": float(speed * dt / dx),
        "continuum_speed_m_s": speed,
        "discrete_staggered_phase_speed_m_s": float(omega_discrete / k),
        "relative_phase_speed_error": abs(float(omega_discrete / (k * speed)) - 1.0),
        "relative_displacement_error_at_quarter_period": error,
    }


def staggered_grid_reference_checks(
    grid_spacings_mm: tuple[float, ...] = (1.0, 0.5, 0.25),
    wavelength_mm: float = 24.0,
) -> list[dict]:
    rows = []
    for mode in ("P", "S"):
        mode_rows = [
            _staggered_1d_plane_wave(mode, dx, wavelength_mm)
            for dx in grid_spacings_mm
        ]
        for index, row in enumerate(mode_rows):
            row["observed_displacement_error_order"] = None
            if index > 0:
                previous = mode_rows[index - 1]
                ratio = previous["relative_displacement_error_at_quarter_period"] / max(
                    row["relative_displacement_error_at_quarter_period"], 1e-30
                )
                h_ratio = previous["grid_spacing_mm"] / row["grid_spacing_mm"]
                row["observed_displacement_error_order"] = float(np.log(ratio) / np.log(h_ratio))
        rows.extend(mode_rows)
    return rows



def collocated_time_step_checks(
    grid_spacing_mm: float = 0.5,
    wavelength_mm: float = 24.0,
    target_3d_cfls: tuple[float, ...] = (0.4, 0.2, 0.1),
) -> list[dict]:
    """Isolate time-integration error using the collocated solver's plane-wave eigenmode.

    Spatial spacing and the discrete spatial frequency are fixed. Only dt changes.
    The undamped second-order recurrence is the temporal update used by ElasticWaveFDTD.
    """
    if grid_spacing_mm <= 0 or wavelength_mm <= 0 or not target_3d_cfls:
        raise ValueError("Positive grid spacing, wavelength and CFL levels are required")
    cfg = ElasticConfig()
    dx = grid_spacing_mm * 1e-3
    k = 2.0 * np.pi / (wavelength_mm * 1e-3)
    cp_max = cfg.p_wave_speed_m_s
    kh = abs(np.sin(k * dx) / dx)
    rows = []
    for mode, speed in (("P", cfg.p_wave_speed_m_s), ("S", cfg.s_wave_speed_m_s)):
        omega_h = speed * kh
        stop_time = np.pi / (2.0 * omega_h)
        mode_rows = []
        for target_cfl in target_3d_cfls:
            if not (0 < target_cfl < 0.5):
                raise ValueError("Target 3-D CFL values must lie in (0, 0.5)")
            dt_target = target_cfl * dx / (np.sqrt(3.0) * cp_max)
            n_steps = int(np.ceil(stop_time / dt_target))
            dt = stop_time / n_steps
            displacement = 1.0
            previous = 1.0 - 0.5 * omega_h**2 * dt**2
            for _ in range(n_steps):
                next_value = 2.0 * displacement - previous - dt**2 * omega_h**2 * displacement
                previous, displacement = displacement, next_value
            discrete_omega = 2.0 / dt * np.arcsin(omega_h * dt / 2.0)
            mode_rows.append({
                "mode": mode,
                "grid_spacing_mm": float(grid_spacing_mm),
                "wavelength_mm": float(wavelength_mm),
                "target_3d_cfl": float(target_cfl),
                "actual_3d_cfl_using_max_p_speed": float(cp_max * dt * np.sqrt(3.0) / dx),
                "time_steps_to_quarter_discrete_period": int(n_steps),
                "dt_ns": float(dt * 1e9),
                "continuum_speed_m_s": float(speed),
                "discrete_spatial_omega_rad_s": float(omega_h),
                "relative_temporal_phase_speed_error": abs(float(discrete_omega / omega_h - 1.0)),
                "quarter_period_residual_amplitude": abs(float(displacement)),
                "observed_time_error_order": None,
            })
        for index in range(1, len(mode_rows)):
            previous_error = mode_rows[index - 1]["quarter_period_residual_amplitude"]
            current_error = mode_rows[index]["quarter_period_residual_amplitude"]
            dt_ratio = mode_rows[index - 1]["dt_ns"] / mode_rows[index]["dt_ns"]
            mode_rows[index]["observed_time_error_order"] = float(
                np.log(previous_error / current_error) / np.log(dt_ratio)
            )
        rows.extend(mode_rows)
    return rows

def run_elastic_verification(output_dir: str | Path = "elastic_verification",
                             seed: int = 2026) -> dict:
    """Run plane-wave, polarisation, and independent staggered-grid convergence checks."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    collocated = collocated_plane_wave_checks()
    time_step = collocated_time_step_checks()
    staggered = staggered_grid_reference_checks()
    pd.DataFrame(collocated).to_csv(out / "collocated_plane_wave_checks.csv", index=False)
    pd.DataFrame(time_step).to_csv(out / "collocated_time_step_checks.csv", index=False)
    pd.DataFrame(staggered).to_csv(out / "staggered_grid_reference_checks.csv", index=False)

    report = {
        "evidence_type": "synthetic/numerical verification against homogeneous analytic plane waves",
        "seed": int(seed),
        "material_reference": "NIST Y-TZP room-temperature reference values; isotropic baseline",
        "material": {
            "density_kg_m3": ElasticConfig().zirconia_density_kg_m3,
            "young_modulus_gpa": ElasticConfig().zirconia_young_modulus_pa / 1e9,
            "poisson_ratio": ElasticConfig().zirconia_poisson_ratio,
            "p_wave_speed_m_s": ElasticConfig().p_wave_speed_m_s,
            "s_wave_speed_m_s": ElasticConfig().s_wave_speed_m_s,
            "analytic_20mm_arrival_us": {
                "P": 20e-3 / ElasticConfig().p_wave_speed_m_s * 1e6,
                "S": 20e-3 / ElasticConfig().s_wave_speed_m_s * 1e6,
            },
        },
        "collocated_3d_operator_checks": collocated,
        "collocated_time_step_convergence": time_step,
        "independent_1d_staggered_velocity_stress_reference": staggered,
        "interpretation": [
            "Collocated operator phase speeds are compared with the exact discrete symbol and continuum P/S speeds.",
            "P and S polarisation leakage is measured on homogeneous plane waves away from boundaries.",
            "The independent staggered-grid reference solves 1-D homogeneous velocity-stress equations with periodic boundaries.",
            "Quarter-period displacement error is compared at multiple grid spacings to assess convergence.",
            "At fixed grid spacing, the collocated second-order temporal recurrence is tested at successively smaller time steps.",
        ],
        "limitations": [
            "This is not a 3-D staggered-grid benchmark of the heterogeneous solver.",
            "Homogeneous plane waves do not validate reflections, free surfaces, milled boundaries, or P-to-S/S-to-P mode conversion at interfaces.",
            "The current collocated solver uses a simple np.gradient composition; these checks do not establish energy conservation for heterogeneous media.",
            "The staggered reference is a separate 1-D solver, not an external software package or full FEM comparison.",
            "No physical zirconia sample, AE sensor or milling machine is involved.",
        ],
        "next_steps": [
            "Compare full 3-D heterogeneous wavefields with an established elastic solver.",
            "Add 3-D interface reflection and mode-conversion benchmarks.",
            "Measure energy growth/decay and grid convergence for realistic boundary conditions.",
            "Calibrate material, attenuation, sensor and fixture properties using the target setup.",
        ],
    }
    (out / "elastic_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for mode in ("P", "S"):
        rows = [r for r in time_step if r["mode"] == mode]
        ax.loglog([r["dt_ns"] for r in rows],
                  [r["quarter_period_residual_amplitude"] for r in rows],
                  "o-", label=f"{mode}-mode temporal update")
    ax.set_xlabel("Time step (ns)")
    ax.set_ylabel("Quarter-period residual amplitude")
    ax.set_title("Collocated solver time-step convergence (fixed grid)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "collocated_time_step_convergence.png", dpi=170)
    plt.close(fig)

    for mode in ("P", "S"):
        rows = [r for r in staggered if r["mode"] == mode]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.loglog([r["grid_spacing_mm"] for r in rows],
                  [r["relative_displacement_error_at_quarter_period"] for r in rows],
                  "o-", label=f"{mode}-mode staggered reference")
        hs = np.asarray([r["grid_spacing_mm"] for r in rows], float)
        es = np.asarray([r["relative_displacement_error_at_quarter_period"] for r in rows], float)
        guide = es[-1] * (hs / hs[-1])**2
        ax.loglog(hs, guide, "--", label="second-order guide")
        ax.set_xlabel("Grid spacing (mm)")
        ax.set_ylabel("Relative displacement error")
        ax.set_title(f"{mode}-mode independent staggered-grid convergence")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"staggered_{mode.lower()}_convergence.png", dpi=170)
        plt.close(fig)

    frame = pd.DataFrame(collocated)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for mode in ("P", "S"):
        rows = frame[frame["mode"] == mode]
        ax.loglog(rows.grid_spacing_mm, rows.relative_error_vs_continuum,
                  "o-", label=f"{mode}-mode collocated operator")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("Relative phase-speed error")
    ax.set_title("3-D collocated operator: homogeneous P/S plane waves")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "collocated_plane_wave_grid_convergence.png", dpi=170)
    plt.close(fig)

    return {
        "evidence_type": report["evidence_type"],
        "p_wave_speed_m_s": report["material"]["p_wave_speed_m_s"],
        "s_wave_speed_m_s": report["material"]["s_wave_speed_m_s"],
        "collocated_checks": collocated,
        "staggered_reference_checks": staggered,
        "time_step_checks": time_step,
        "limitations": report["limitations"],
    }
