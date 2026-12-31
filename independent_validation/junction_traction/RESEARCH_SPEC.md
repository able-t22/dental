# Research specification: rank-aware traction-free junction closure

## 1. Target

Develop a 3-D elastic-wave boundary closure for internal cavities where two or three traction-free faces meet. The target is a junction treatment that (a) enforces all incident-face traction constraints simultaneously, (b) does not suppress stress directions that are not constrained by those face normals, and (c) participates in a global discrete energy estimate.

## 2. Governing continuum problem

In the solid region:

\[
\rho\,\dot{\mathbf v}=\nabla\!\cdot\boldsymbol\sigma+\mathbf f,
\qquad
\dot{\boldsymbol\sigma}=\mathsf C:\nabla^s\mathbf v,
\qquad
\boldsymbol\sigma\mathbf n_f=\mathbf 0
\]

At a junction, all incident-face conditions apply together. In stress Voigt order
\(\boldsymbol\sigma_V=[\sigma_{xx},\sigma_{yy},\sigma_{zz},\sigma_{yz},\sigma_{xz},\sigma_{xy}]^T\),

\[
T(\mathbf n)=\begin{bmatrix}
n_x&0&0&0&n_z&n_y\\
0&n_y&0&n_z&0&n_x\\
0&0&n_z&n_y&n_x&0
\end{bmatrix},
\qquad
G_J=\begin{bmatrix}T(\mathbf n_1)\\\vdots\\T(\mathbf n_m)\end{bmatrix}.
\]

The simultaneous local constraint is \(G_J\boldsymbol\sigma_V=0\).

For two nonparallel faces, the generic rank of \(G_J\) is five: one stress direction parallel to the edge remains admissible. For three linearly independent face normals, the rank is six. This rank statement is the geometric distinction to test; it should not be replaced by a blanket assumption that every edge/corner trace has zero stress in every component.

## 3. Candidate local operator

Let \(C_J\) be the positive-definite solid stiffness at the shared junction trace. Use the elastic-compliance norm
\(\|\delta\sigma\|_{C_J^{-1}}^2=\delta\sigma^T C_J^{-1}\delta\sigma\).
The minimum-change stress satisfying all incident-face constraints is

\[
P_J=I-C_JG_J^T(G_JC_JG_J^T)^+G_J,
\qquad
\boldsymbol\sigma_{J,\mathrm{adm}}=P_J\boldsymbol\sigma_J.
\]

The Moore-Penrose inverse is required because stacked face constraints can be redundant. Algebraically, the operator should satisfy

\[
G_JP_J=0,\qquad P_J^2=P_J,\qquad
P_J^TC_J^{-1}=C_J^{-1}P_J.
\]

For time stepping, the intended use is to constrain the shared boundary stress-trace update, not to project all bulk stress cells. The boundary trace must be reconstructed consistently from the solver's staggered locations.

## 4. Global energy requirement

The local projector is not, by itself, a proof of stability. The discrete strain and divergence operators must be paired by a summation-by-parts/adjoint identity and must use the same shared face/edge/corner trace. The target semi-discrete energy is

\[
E_h=\tfrac12\mathbf v^TM_\rho\mathbf v
+\tfrac12\boldsymbol\sigma^TM_{C^{-1}}\boldsymbol\sigma.
\]

The global identity should reduce to source work plus outer-boundary flux; the cavity contribution must be zero. For an undamped, source-free closed test, the scheme should conserve its semi-discrete energy. For a staggered leapfrog implementation, derive and monitor the corresponding modified fully-discrete energy under the CFL restriction. With PML, include auxiliary-state energy/dissipation in the balance.

## 5. Validation matrix

1. Single planar face with x-, y-, and z-normal cavities.
2. Orthogonal and oblique dihedral edges; verify five independent traction constraints and preservation of the edge-parallel stress.
3. Trihedral corner; verify rank six.
4. Closed cuboid cavity, then rotated/oblique geometries.
5. Grid-translation and refinement studies.
6. Material sensitivity, including higher Poisson ratios.

For waveform comparison, record all three particle-velocity components at identical receiver coordinates. Align staggered component locations, time levels, source normalization, interpolation, and PML setup before calculating differences. Report normalized waveform error, cross-correlation lag, peak-amplitude error, phase error by arrival/reflection window, normalized traction residual, and discrete energy drift.

## 6. Deepwave comparator and prior-art caution

Use the same isotropic model, vacuum mask, grid, time step, source, receiver coordinates, outer PML, and interpolation in Deepwave. Pin the exact version/backend. Deepwave is a comparator, not an unquestionable ground truth; where practical, add an independent spectral-element or analytic reference.

Existing free-surface and irregular-topography methods already cover broad categories of surface treatment. The candidate differentiator to investigate is the rank-aware, compliance-metric, simultaneous multi-normal constraint on shared 3-D cavity-junction traces, including retention of admissible edge-parallel stress, together with a global discrete energy proof and quantified receiver-waveform benefit. This is a research distinction, not a patentability or freedom-to-operate conclusion.

## 7. Current prototype status

The accompanying Python module implements only the local traction matrices and compliance-metric projector. Six unit tests pass for single face, orthogonal edge, oblique edge, trihedral corner, redundant normals, projector idempotence, and compliance-metric self-adjointness. It is not yet integrated into a time-stepping solver and has not generated receiver waveforms.
