"""Rank-aware traction constraints for intersecting 3-D elastic free surfaces.

This is a mathematical prototype, not a complete wave propagator or an SBP-SAT
boundary implementation.

Stress Voigt ordering: [s_xx, s_yy, s_zz, s_yz, s_xz, s_xy].
The isotropic stiffness matrix uses engineering shear strains
[eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

Array = np.ndarray


def _unit_normal(normal: Iterable[float]) -> Array:
    n = np.asarray(normal, dtype=float)
    if n.shape != (3,):
        raise ValueError(f"A face normal must have shape (3,), got {n.shape}.")
    if not np.all(np.isfinite(n)):
        raise ValueError("Face normals must contain only finite values.")
    norm = float(np.linalg.norm(n))
    if norm <= np.finfo(float).eps:
        raise ValueError("A face normal must be non-zero.")
    return n / norm


def traction_matrix(normal: Iterable[float]) -> Array:
    """Return T(n) such that T(n) @ stress_voigt equals sigma @ n."""
    nx, ny, nz = _unit_normal(normal)
    # Voigt ordering is [xx, yy, zz, yz, xz, xy].
    return np.array(
        [
            [nx, 0.0, 0.0, 0.0, nz, ny],
            [0.0, ny, 0.0, nz, 0.0, nx],
            [0.0, 0.0, nz, ny, nx, 0.0],
        ],
        dtype=float,
    )


def stacked_traction_matrix(normals: Iterable[Iterable[float]]) -> Array:
    """Stack all incident-face traction maps into one junction constraint."""
    normal_list = list(normals)
    if not normal_list:
        raise ValueError("At least one incident face normal is required.")
    return np.vstack([traction_matrix(n) for n in normal_list])


def isotropic_stiffness(lam: float, mu: float) -> Array:
    """Build the 6x6 isotropic stiffness matrix in the documented Voigt order."""
    lam = float(lam)
    mu = float(mu)
    if not np.isfinite(lam) or not np.isfinite(mu):
        raise ValueError("Lamé parameters must be finite.")
    if mu <= 0.0 or (3.0 * lam + 2.0 * mu) <= 0.0:
        raise ValueError("Require mu > 0 and 3*lambda + 2*mu > 0.")

    c = np.zeros((6, 6), dtype=float)
    c[:3, :3] = lam
    c[0, 0] += 2.0 * mu
    c[1, 1] += 2.0 * mu
    c[2, 2] += 2.0 * mu
    c[3, 3] = mu
    c[4, 4] = mu
    c[5, 5] = mu
    return c


def energy_orthogonal_projector(
    stiffness: Array,
    normals: Iterable[Iterable[float]],
    *,
    rcond: float = 1.0e-12,
) -> Array:
    r"""Return the compliance-metric projector onto all traction-free constraints.

    For G formed by stacking T(n_f), this constructs
    P = I - C G.T (G C G.T)^+ G.
    The result satisfies G P ~= 0, P^2 ~= P, and
    P.T C^{-1} ~= C^{-1} P. It acts on a shared boundary stress trace;
    it must not be applied indiscriminately to bulk stress cells.
    """
    c = np.asarray(stiffness, dtype=float)
    if c.shape != (6, 6):
        raise ValueError(f"stiffness must have shape (6, 6), got {c.shape}.")
    if not np.all(np.isfinite(c)):
        raise ValueError("stiffness must contain only finite values.")
    if not np.allclose(c, c.T, rtol=1.0e-10, atol=1.0e-12):
        raise ValueError("stiffness must be symmetric.")
    eig_min = float(np.linalg.eigvalsh(c).min())
    if eig_min <= 0.0:
        raise ValueError("stiffness must be positive definite in the solid.")
    if not (0.0 < rcond < 1.0):
        raise ValueError("rcond must lie strictly between 0 and 1.")

    g = stacked_traction_matrix(normals)
    gram = g @ c @ g.T
    gram_pinv = np.linalg.pinv(gram, rcond=rcond, hermitian=True)
    return np.eye(6) - c @ g.T @ gram_pinv @ g


def project_stress_trace(
    stress_voigt: Array,
    stiffness: Array,
    normals: Iterable[Iterable[float]],
) -> Array:
    """Project one six-component stress trace into the joint traction kernel."""
    stress = np.asarray(stress_voigt, dtype=float)
    if stress.shape != (6,):
        raise ValueError(f"stress_voigt must have shape (6,), got {stress.shape}.")
    return energy_orthogonal_projector(stiffness, normals) @ stress


def project_stress_rate(
    stress_rate_voigt: Array,
    stiffness: Array,
    normals: Iterable[Iterable[float]],
) -> Array:
    """Constrain a boundary stress-rate so an admissible trace stays admissible.

    In a time-stepper, use this only on the reconstructed shared boundary trace,
    with the momentum/divergence update built from the compatible adjoint
    boundary operator. That global compatibility is required for an energy proof.
    """
    rate = np.asarray(stress_rate_voigt, dtype=float)
    if rate.shape != (6,):
        raise ValueError(f"stress_rate_voigt must have shape (6,), got {rate.shape}.")
    return energy_orthogonal_projector(stiffness, normals) @ rate


@dataclass(frozen=True)
class ProjectorDiagnostics:
    constraint_rank: int
    stress_nullity: int
    traction_residual: float
    idempotence_error: float
    compliance_self_adjoint_error: float


def diagnose_projector(
    stiffness: Array,
    normals: Iterable[Iterable[float]],
) -> ProjectorDiagnostics:
    """Return algebraic diagnostics for a junction projector."""
    c = np.asarray(stiffness, dtype=float)
    g = stacked_traction_matrix(normals)
    p = energy_orthogonal_projector(c, normals)
    compliance = np.linalg.inv(c)
    return ProjectorDiagnostics(
        constraint_rank=int(np.linalg.matrix_rank(g)),
        stress_nullity=int(6 - np.linalg.matrix_rank(g)),
        traction_residual=float(np.linalg.norm(g @ p, ord=2)),
        idempotence_error=float(np.linalg.norm(p @ p - p, ord=2)),
        compliance_self_adjoint_error=float(
            np.linalg.norm(p.T @ compliance - compliance @ p, ord=2)
        ),
    )
