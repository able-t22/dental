# Rank-aware junction closure: discrete energy identity and verification scope

## Scope

The implementation in \`src/dental_ae/staggered_junction.py\` applies a local
compliance-energy projection to the native staggered stress degrees of freedom
at intersecting, axis-aligned voxel-cavity faces. It is enabled by
\`StaggeredConfig3D.rank_aware_junction_closure\`; it is off by default so that
previous solver baselines remain reproducible.

The closure is limited to voxelised, axis-aligned geometry. It is not yet a
curved/oblique boundary scheme, nor a proof that the entire explicit time
integrator is stable for arbitrary meshes and time steps.

## Staggered trace and joint traction constraints

At a junction \(J\), let \(q_J\) be the vector of nearby staggered stress
degrees of freedom. The reconstruction operator \(E_J\) gathers/interpolates
those degrees of freedom to one common six-component trace, in Voigt order

\[
\sigma_J=(\sigma_{xx},\sigma_{yy},\sigma_{zz},
          \sigma_{yz},\sigma_{xz},\sigma_{xy})^T.
\]

For each incident free face with unit normal \(n_f\), the traction operator
\(T(n_f)\) maps the common stress trace to \(\sigma_J n_f\). Stacking all
incident faces gives \(G_J\). The local constraint matrix is

\[
A_J = G_J E_J,\qquad A_J q_J=0.
\]

For axis-aligned orthogonal faces, the geometric traction matrix has rank five
at a two-face edge and rank six at a three-face corner. The edge-parallel
stress is admissible: for example, at an \(x/y\) edge, \(\sigma_{zz}\) is not
constrained by either incident face. The staggered active masks can already
eliminate some stress degrees of freedom, so the rank of \(A_J\) can be lower
than the geometric rank of \(G_J\); the pseudoinverse handles these redundant
or structurally unavailable constraints.

## Compliance-energy projection

Let \(W_J\) be the restriction of the global compliance-energy metric to the
local stress degrees of freedom. Its inverse contains the isotropic normal
stiffness block for each cell-centred \((\sigma_{xx},\sigma_{yy},\sigma_{zz})\)
triplet and the corresponding harmonic shear modulus for each active
staggered shear degree of freedom. The local projection is

\[
\Pi_J =
I-W_J^{-1}A_J^T
  (A_J W_J^{-1}A_J^T)^+ A_J.
\]

It satisfies, to floating-point tolerance,

\[
A_J\Pi_J=0,\qquad
\Pi_J^2=\Pi_J,\qquad
\Pi_J^T W_J=W_J\Pi_J.
\]

Therefore it is orthogonal in the compliance-energy metric. For any local
stress vector,

\[
\|\Pi_Jq_J\|_{W_J}^2
=
\|q_J\|_{W_J}^2
-
\|(I-\Pi_J)q_J\|_{W_J}^2
\leq
\|q_J\|_{W_J}^2.
\]

The implementation performs cyclic projections over overlapping edge/corner
stencils. Each local operation is non-expansive in the same global stress
energy metric, so a sequence of such operations cannot increase elastic
stress energy. Because stencils overlap, a finite number of sweeps can leave a
nonzero residual at a previously visited junction. The solver records
\`junction_count\`, \`sweeps\`, \`max_relative_traction_residual\`, and
\`converged\`; a non-converged result must not be described as exact traction
enforcement.

## Compatible bulk power identity

The existing staggered solver pairs its stress-divergence operator \(D_h\)
with its strain-rate operator \(B_h\). With the velocity mass/volume matrix
\(M_v\) and stress compliance matrix \(W_\sigma\), the semi-discrete equations
are written

\[
M_v\dot v = D_h\sigma,\qquad
\dot\sigma = W_\sigma^{-1}B_hv.
\]

The weighted discrete adjoint relation, including the implemented mask and
staggered volume factors, is

\[
v^T D_h\sigma + \sigma^T B_hv = 0
\]

for the supported periodic-shell/internal-void configuration. Hence the
semi-discrete energy

\[
\mathcal E_h =
\frac12 v^T M_vv+
\frac12\sigma^T W_\sigma\sigma
\]

obeys

\[
\frac{d\mathcal E_h}{dt}
=
v^TD_h\sigma+
\sigma^TB_hv=0.
\]

The code's \`instantaneous_power_balance()\` evaluates this algebraic identity
using the actual staggered arrays. The new integration test applies the
junction closure to random admissible fields and checks that the power
imbalance remains below \(10^{-12}\).

The junction projection is an additional dissipative operation on the stress
state. Since it is non-expansive in \(W_\sigma\), it cannot increase
\(\mathcal E_h\) at the projection instant; it leaves the velocity mass term
unchanged. It does not alter the bulk divergence/strain-rate adjoint pair.

## Verified tests

The branch test suite now covers:

- rank-five edge and rank-six corner geometry;
- local projector idempotence, traction-kernel membership and
  compliance-metric self-adjointness;
- preservation of an admissible edge-parallel stress state;
- non-increase of elastic stress energy under cyclic junction projections;
- unchanged roundoff-level bulk power balance after closure;
- the integrated solver path with the closure enabled.

GitHub Actions on this branch has passed the ordinary Python test and
elastic-verification job for the first integration commit. The all-component
Deepwave workflow is a separate job and must pass before any fresh cavity
waveform agreement is claimed.

## Important limitation: semi-discrete versus fully discrete stability

The identity above is a spatial/semi-discrete power identity plus a
non-expansive projection result. The present explicit staggered time stepper
has bounded-energy regression tests and a conservative CFL guard, but this
document does **not** claim a complete fully discrete leapfrog energy theorem
for arbitrary heterogeneous voxel geometries. That requires a separate
time-level analysis of the staggered update and its boundary closure.

## Deepwave comparison scope

The cavity benchmark records \(v_x\), \(v_y\), and \(v_z\) at every receiver.
Both models contain the same six-cell zero-stiffness/zero-buoyancy buffer
around the stock. Deepwave is run with zero outer PML width because its
elastic propagator does not support periodic boundary guard faces; its
zero-width outer elastic guard is not the same discrete rule as the local
solver's periodic array edge. The buffer is intended to isolate the active
stock from either outer face. This is a boundary-isolated numerical
comparison, not an assertion that the two outer guard algorithms are
identical.

A fresh external comparison requires the Deepwave job to finish and its
artifacts to be inspected. It is not evidence of physical zirconia milling,
fracture-source fidelity, sensor coupling, or experimental validation.
