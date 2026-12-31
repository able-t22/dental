import numpy as np

from dental_ae.staggered_junction import (
    apply_staggered_junction_closure,
    build_staggered_junction_projectors,
)


def _geometry(shape=(12, 12, 12)):
    solid = np.ones(shape, dtype=bool)
    solid[4:8, 4:8, 4:8] = False
    edge_xy = solid & np.roll(solid, 1, 0) & np.roll(solid, 1, 1)
    edge_xy &= np.roll(np.roll(solid, 1, 0), 1, 1)
    edge_xz = solid & np.roll(solid, 1, 0) & np.roll(solid, 1, 2)
    edge_xz &= np.roll(np.roll(solid, 1, 0), 1, 2)
    edge_yz = solid & np.roll(solid, 1, 1) & np.roll(solid, 1, 2)
    edge_yz &= np.roll(np.roll(solid, 1, 1), 1, 2)
    lam = np.full(shape, 2.0)
    mu = np.full(shape, 3.0)
    shear = [np.full(shape, 3.0) for _ in range(3)]
    projectors = build_staggered_junction_projectors(
        solid, lam, mu, *shear, edge_xy, edge_xz, edge_yz
    )
    return solid, edge_xy, edge_xz, edge_yz, shear, projectors


def _random_fields(solid, edge_xy, edge_xz, edge_yz, seed=13):
    rng = np.random.default_rng(seed)
    fields = {
        name: rng.normal(size=solid.shape)
        for name in ("sxx", "syy", "szz", "sxy", "sxz", "syz")
    }
    for name in ("sxx", "syy", "szz"):
        fields[name][~solid] = 0.0
    for name, mask in (("sxy", edge_xy), ("sxz", edge_xz), ("syz", edge_yz)):
        fields[name][~mask] = 0.0
    return fields


def _elastic_stress_energy(fields, solid, shear_moduli):
    c_normal = np.full((3, 3), 2.0)
    c_normal[np.diag_indices(3)] += 6.0
    compliance = np.linalg.inv(c_normal)
    normal_energy = 0.0
    for index in np.argwhere(solid):
        point = tuple(index)
        stress = np.asarray([fields[name][point] for name in ("sxx", "syy", "szz")])
        normal_energy += 0.5 * stress @ compliance @ stress
    shear_energy = 0.0
    for name, modulus in zip(("sxy", "sxz", "syz"), shear_moduli):
        shear_energy += 0.5 * float(np.sum(fields[name] ** 2 / modulus))
    return normal_energy + shear_energy


def test_voxel_box_builds_rank_five_edges_and_rank_six_corners():
    *_, projectors = _geometry()
    ranks = {projector.constraint_rank for projector in projectors}
    assert 5 in ranks
    assert 6 in ranks
    assert len(projectors) > 0


def test_each_shared_trace_projection_is_idempotent_and_traction_free():
    *_, projectors = _geometry()
    projector = next(item for item in projectors if item.constraint_rank == 5)
    operator = projector.operator
    projection = np.eye(len(projector.dofs)) - projector.correction @ operator
    np.testing.assert_allclose(projection @ projection, projection, atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(operator @ projection, 0.0, atol=2e-10, rtol=2e-10)
    metric = np.linalg.inv(projector.metric_inverse)
    np.testing.assert_allclose(
        projection.T @ metric, metric @ projection, atol=2e-9, rtol=2e-9
    )


def test_cyclic_staggered_closure_cannot_increase_elastic_stress_energy():
    solid, edge_xy, edge_xz, edge_yz, shear, projectors = _geometry()
    fields = _random_fields(solid, edge_xy, edge_xz, edge_yz)
    before = _elastic_stress_energy(fields, solid, shear)
    result = apply_staggered_junction_closure(fields, projectors, max_sweeps=8)
    after = _elastic_stress_energy(fields, solid, shear)
    assert np.isfinite(after)
    assert after <= before * (1.0 + 1e-12)
    assert result["junction_count"] == len(projectors)
    assert result["max_relative_traction_residual"] < 1.0


def test_xy_edge_projection_preserves_admissible_edge_parallel_stress():
    *_, projectors = _geometry()
    projector = next(
        item for item in projectors
        if item.constraint_rank == 5
        and (1, 0, 0) in item.normals
        and (0, 1, 0) in item.normals
    )
    # At an x/y edge, sigma_zz is parallel to the edge and is already in the
    # joint traction kernel. The projection must leave this admissible state.
    values = np.zeros(len(projector.dofs), dtype=float)
    for index, dof in enumerate(projector.dofs):
        if dof[0] == "szz":
            values[index] = 1.0
    np.testing.assert_allclose(projector.operator @ values, 0.0, atol=1e-12)
    projected = values - projector.correction @ (projector.operator @ values)
    np.testing.assert_allclose(projected, values, atol=1e-12, rtol=1e-12)
