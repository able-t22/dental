"""Energy-orthogonal traction closure for intersecting voxel-cavity faces.

The implementation operates on native staggered stress degrees of freedom.
It reconstructs a shared six-component trace at every exposed edge/corner,
enforces all incident-face traction constraints simultaneously, and scatters
the minimum compliance-energy correction back to the staggered stress DOFs.

This first implementation supports axis-aligned voxel geometry. It does not
claim support for curved/oblique boundaries or replace the compatible bulk
stress-divergence / strain-rate operators.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

import numpy as np

from .junction_traction import stacked_traction_matrix

Array = np.ndarray
_COMPONENTS = ("sxx", "syy", "szz", "sxy", "sxz", "syz")
_NORMALS = {"sxx": 0, "syy": 1, "szz": 2}
_SHEARS = {"sxy": 3, "sxz": 4, "syz": 5}
# Per-axis location: 0 = cell centre (half index), 1 = grid face (integer).
_LOCATIONS = {
    "sxx": (0, 0, 0), "syy": (0, 0, 0), "szz": (0, 0, 0),
    "sxy": (1, 1, 0), "sxz": (1, 0, 1), "syz": (0, 1, 1),
}


@dataclass(frozen=True)
class StaggeredJunctionProjector:
    site: tuple[float, float, float]
    normals: tuple[tuple[int, int, int], ...]
    dofs: tuple[tuple[str, int, int, int], ...]
    gather: Array
    traction: Array
    metric_inverse: Array
    correction: Array
    constraint_rank: int

    @property
    def operator(self) -> Array:
        return self.traction @ self.gather


def _neighbour(index, axis, step, shape):
    out = list(index)
    out[axis] = (out[axis] + step) % shape[axis]
    return tuple(out)


def _axis_support(site_coord: float, dof_is_face: int) -> tuple[int, ...]:
    nearest_integer = abs(site_coord - round(site_coord)) < 1e-10
    if nearest_integer and dof_is_face:
        return (int(round(site_coord)),)
    if not nearest_integer and not dof_is_face:
        return (int(np.floor(site_coord)),)
    if nearest_integer:
        face = int(round(site_coord))
        return (face - 1, face)
    cell = int(np.floor(site_coord))
    return (cell, cell + 1)


def _trace_support(site, component, active):
    supports = [_axis_support(site[a], _LOCATIONS[component][a]) for a in range(3)]
    candidates = list(product(*supports))
    valid = [
        tuple(map(int, p)) for p in candidates
        if all(0 <= p[a] < active.shape[a] for a in range(3)) and bool(active[p])
    ]
    if not valid:
        return ()
    weight = 1.0 / len(valid)
    return tuple((p, weight) for p in valid)


def _incident_faces(solid: Array):
    """Collect exposed axis-aligned faces by their shared edges and corners."""
    shape = tuple(int(v) for v in solid.shape)
    edge_normals = {}
    corner_normals = {}
    for raw in np.argwhere(solid):
        cell = tuple(int(v) for v in raw)
        for axis in range(3):
            for sign in (-1, 1):
                if solid[_neighbour(cell, axis, sign, shape)]:
                    continue
                normal = [0, 0, 0]
                normal[axis] = sign
                normal = tuple(normal)
                base = [v + 0.5 for v in cell]
                base[axis] = float(cell[axis] + (1 if sign > 0 else 0))
                tangent_axes = [a for a in range(3) if a != axis]
                for edge_axis in tangent_axes:
                    for side in (0, 1):
                        q = list(base)
                        q[edge_axis] = float(cell[edge_axis] + side)
                        edge_normals.setdefault(tuple(q), set()).add(normal)
                a0, a1 = tangent_axes
                for side0, side1 in product((0, 1), repeat=2):
                    q = list(base)
                    q[a0] = float(cell[a0] + side0)
                    q[a1] = float(cell[a1] + side1)
                    corner_normals.setdefault(tuple(q), set()).add(normal)

    sites = []
    for site, normals in (*edge_normals.items(), *corner_normals.items()):
        normals = tuple(sorted(normals))
        rank = int(np.linalg.matrix_rank(stacked_traction_matrix(normals), tol=1e-10))
        if rank > 3:
            sites.append((site, normals, rank))
    return sorted(
        sites,
        key=lambda item: (sum(float(v).is_integer() for v in item[0]), item[0]),
    )


def _build_one_projector(site, normals, rank, lam, mu, mu_xy, mu_xz, mu_yz,
                         solid, edge_xy, edge_xz, edge_yz):
    active = {
        "sxx": solid, "syy": solid, "szz": solid,
        "sxy": edge_xy, "sxz": edge_xz, "syz": edge_yz,
    }
    supports = {name: _trace_support(site, name, active[name]) for name in _COMPONENTS}
    dofs = []
    for name in _COMPONENTS:
        dofs.extend((name, *index) for index, _ in supports[name])
    dofs = tuple(dict.fromkeys(dofs))
    if not dofs:
        return None
    dof_index = {dof: i for i, dof in enumerate(dofs)}
    gather = np.zeros((6, len(dofs)), dtype=float)
    for name in _COMPONENTS:
        row = _NORMALS.get(name, _SHEARS.get(name))
        for index, weight in supports[name]:
            gather[row, dof_index[(name, *index)]] += weight

    # W^{-1} is the elastic stiffness in the stress-DOF energy metric.
    metric_inverse = np.zeros((len(dofs), len(dofs)), dtype=float)
    cells = sorted({dof[1:] for dof in dofs if dof[0] in _NORMALS})
    for cell in cells:
        keys = [(name, *cell) for name in ("sxx", "syy", "szz")]
        indices = [dof_index[key] for key in keys if key in dof_index]
        if len(indices) != 3:
            raise RuntimeError("Normal stress support must contain a complete triplet")
        lmb, shear = float(lam[cell]), float(mu[cell])
        block = np.full((3, 3), lmb, dtype=float)
        block[np.diag_indices(3)] += 2.0 * shear
        metric_inverse[np.ix_(indices, indices)] = block
    shear_moduli = {"sxy": mu_xy, "sxz": mu_xz, "syz": mu_yz}
    for dof, index in dof_index.items():
        if dof[0] in _SHEARS:
            metric_inverse[index, index] = float(shear_moduli[dof[0]][dof[1:]])

    g = stacked_traction_matrix(normals)
    operator = g @ gather
    gram = operator @ metric_inverse @ operator.T
    gram_pinv = np.linalg.pinv(gram, rcond=1e-12, hermitian=True)
    correction = metric_inverse @ operator.T @ gram_pinv
    return StaggeredJunctionProjector(
        tuple(float(v) for v in site), tuple(normals), dofs, gather, g,
        metric_inverse, correction, int(rank),
    )


def build_staggered_junction_projectors(
    solid_mask, lam, mu, mu_xy, mu_xz, mu_yz,
    solid_edge_xy, solid_edge_xz, solid_edge_yz,
):
    """Precompute local projectors for exposed edges/corners with >=2 normals."""
    arrays = (lam, mu, mu_xy, mu_xz, mu_yz,
              solid_edge_xy, solid_edge_xz, solid_edge_yz)
    if any(np.asarray(a).shape != solid_mask.shape for a in arrays):
        raise ValueError("All staggered material and mask arrays must match solid_mask")
    output = []
    for site, normals, rank in _incident_faces(np.asarray(solid_mask, dtype=bool)):
        item = _build_one_projector(
            site, normals, rank, lam, mu, mu_xy, mu_xz, mu_yz,
            solid_mask, solid_edge_xy, solid_edge_xz, solid_edge_yz,
        )
        if item is not None:
            output.append(item)
    return tuple(output)


def _gather_values(projector, fields: Mapping[str, Array]) -> Array:
    return np.asarray([
        fields[name][i, j, k] for name, i, j, k in projector.dofs
    ], dtype=float)


def _scatter_values(projector, fields: Mapping[str, Array], values: Array) -> None:
    for value, (name, i, j, k) in zip(values, projector.dofs):
        fields[name][i, j, k] = value


def apply_staggered_junction_closure(
    fields: Mapping[str, Array],
    projectors: tuple[StaggeredJunctionProjector, ...],
    *,
    max_sweeps: int = 48,
    tolerance: float = 1e-7,
) -> dict:
    """Apply cyclic compliance-orthogonal projections to shared stress traces.

    Each local projection is non-expansive in the common compliance-energy
    metric. Overlapping stencils are swept until their joint residual is small
    or the configured sweep limit is reached. The report preserves the actual
    residual; callers must not silently treat a non-converged sweep as exact.
    """
    if max_sweeps < 1 or tolerance <= 0:
        raise ValueError("max_sweeps and tolerance must be positive")
    required = set(_COMPONENTS)
    if not required.issubset(fields):
        raise ValueError(f"fields must contain {sorted(required)}")
    max_residual = max_relative_residual = 0.0
    sweeps_used = 0
    for sweep in range(max_sweeps):
        for projector in projectors:
            values = _gather_values(projector, fields)
            residual = projector.operator @ values
            if np.linalg.norm(residual) > tolerance * (np.linalg.norm(values) + 1.0):
                _scatter_values(
                    projector, fields, values - projector.correction @ residual
                )
        sweeps_used = sweep + 1
        max_residual = max_relative_residual = 0.0
        for projector in projectors:
            values = _gather_values(projector, fields)
            residual = float(np.linalg.norm(projector.operator @ values))
            relative = residual / (float(np.linalg.norm(values)) + 1.0)
            max_residual = max(max_residual, residual)
            max_relative_residual = max(max_relative_residual, relative)
        if max_relative_residual <= tolerance:
            break
    return {
        "junction_count": len(projectors),
        "sweeps": sweeps_used,
        "max_traction_residual": float(max_residual),
        "max_relative_traction_residual": float(max_relative_residual),
        "converged": bool(max_relative_residual <= tolerance),
        "constraint_ranks": sorted(set(p.constraint_rank for p in projectors)),
        "energy_metric": "compliance-orthogonal local stress projection",
    }
