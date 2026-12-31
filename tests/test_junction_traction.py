import unittest

import numpy as np

from dental_ae.junction_traction import (
    diagnose_projector,
    energy_orthogonal_projector,
    isotropic_stiffness,
    project_stress_trace,
    stacked_traction_matrix,
)


class JunctionProjectorTests(unittest.TestCase):
    def setUp(self):
        self.c = isotropic_stiffness(lam=2.0, mu=3.0)

    def test_single_face_has_three_independent_constraints(self):
        d = diagnose_projector(self.c, [(1, 0, 0)])
        self.assertEqual(d.constraint_rank, 3)
        self.assertEqual(d.stress_nullity, 3)
        self.assertLess(d.traction_residual, 1e-10)

    def test_two_orthogonal_faces_leave_edge_parallel_stress_admissible(self):
        normals = [(1, 0, 0), (0, 1, 0)]
        d = diagnose_projector(self.c, normals)
        self.assertEqual(d.constraint_rank, 5)
        self.assertEqual(d.stress_nullity, 1)
        zz = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        projected = project_stress_trace(zz, self.c, normals)
        np.testing.assert_allclose(projected, zz, atol=1e-10, rtol=1e-10)
        sigma = np.array([2.0, -1.0, 4.0, 0.7, -0.2, 0.9])
        sigma_projected = project_stress_trace(sigma, self.c, normals)
        g = stacked_traction_matrix(normals)
        np.testing.assert_allclose(g @ sigma_projected, 0.0, atol=1e-10)

    def test_three_independent_faces_remove_all_stress_directions(self):
        normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        d = diagnose_projector(self.c, normals)
        self.assertEqual(d.constraint_rank, 6)
        self.assertEqual(d.stress_nullity, 0)
        sigma = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        np.testing.assert_allclose(
            project_stress_trace(sigma, self.c, normals), 0.0, atol=1e-10
        )

    def test_oblique_two_face_junction_preserves_edge_parallel_stress(self):
        n1 = np.array([1.0, 0.0, 0.0])
        n2 = np.array([0.0, 1.0, 1.0])
        n2 /= np.linalg.norm(n2)
        edge = np.cross(n1, n2)
        edge /= np.linalg.norm(edge)
        d = diagnose_projector(self.c, [n1, n2])
        self.assertEqual(d.constraint_rank, 5)
        self.assertEqual(d.stress_nullity, 1)
        stress_tensor = np.outer(edge, edge)
        stress_voigt = np.array([
            stress_tensor[0, 0], stress_tensor[1, 1], stress_tensor[2, 2],
            stress_tensor[1, 2], stress_tensor[0, 2], stress_tensor[0, 1]
        ])
        projected = project_stress_trace(stress_voigt, self.c, [n1, n2])
        np.testing.assert_allclose(projected, stress_voigt, atol=1e-10, rtol=1e-10)

    def test_redundant_face_normal_does_not_change_constraint_space(self):
        p_two = energy_orthogonal_projector(self.c, [(1, 0, 0), (0, 1, 0)])
        p_redundant = energy_orthogonal_projector(
            self.c, [(1, 0, 0), (0, 1, 0), (2, 0, 0)]
        )
        np.testing.assert_allclose(p_redundant, p_two, atol=1e-10, rtol=1e-10)

    def test_projector_is_idempotent_and_compliance_self_adjoint(self):
        p = energy_orthogonal_projector(self.c, [(1, 0, 0), (0, 1, 0)])
        compliance = np.linalg.inv(self.c)
        np.testing.assert_allclose(p @ p, p, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(
            p.T @ compliance, compliance @ p, atol=1e-10, rtol=1e-10
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
