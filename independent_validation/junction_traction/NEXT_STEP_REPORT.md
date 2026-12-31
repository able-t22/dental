# Research milestone: rank-aware traction closure at 3-D cavity junctions

**Status:** local constraint kernel implemented and unit-tested; prior cavity stability and Deepwave results audited; full solver integration and full-waveform validation remain open.

## 1. Refined research objective

Develop a 3-D elastic free-boundary closure for intersecting cavity faces that enforces all incident-face traction constraints simultaneously, preserves stress directions that are not constrained by those faces, and is coupled to the discrete momentum operator so that the complete semi-discrete system has a defensible energy estimate.

The specific candidate contribution is a **rank-aware, compliance-metric projector on one shared edge/corner stress trace**, not generic free-surface handling or a generic irregular-grid reconstruction.

## 2. Governing equations and junction constraints

In the solid domain,

\[
\rho\,\dot{\mathbf v}=\nabla\!\cdot\boldsymbol\sigma+\mathbf f,
\qquad
\dot{\boldsymbol\sigma}=\mathsf C:\nabla^s\mathbf v,
\qquad
\boldsymbol\sigma\mathbf n_f=\mathbf 0
\]

for every cavity face \(f\). With stress ordering
\(\boldsymbol\sigma_V=[\sigma_{xx},\sigma_{yy},\sigma_{zz},\sigma_{yz},\sigma_{xz},\sigma_{xy}]^T\), define

\[
T(\mathbf n)=\begin{bmatrix}
 n_x&0&0&0&n_z&n_y\\
 0&n_y&0&n_z&0&n_x\\
 0&0&n_z&n_y&n_x&0
\end{bmatrix},\qquad
G_J=\begin{bmatrix}T(\mathbf n_1)\\\vdots\\T(\mathbf n_m)\end{bmatrix}.
\]

The shared junction trace must satisfy \(G_J\boldsymbol\sigma_J=0\).

| Junction | Generic rank of \(G_J\) | Admissible stress dimension | Interpretation |
|---|---:|---:|---|
| One face | 3 | 3 | Three traction components vanish |
| Two nonparallel faces | 5 | 1 | Only stress parallel to the edge remains admissible |
| Three independent face normals | 6 | 0 | All six stress components are constrained at the shared trace |

For an orthogonal x/y edge, the admissible component is \(\sigma_{zz}\), parallel to the edge. This is the reason to use the rank of the joint constraint matrix instead of treating every edge as an undifferentiated zero-stress point.

## 3. Candidate local operator

For positive-definite solid stiffness \(C_J\), use the compliance-metric projector

\[
P_J=I-C_JG_J^T(G_JC_JG_J^T)^+G_J.
\]

It is designed to satisfy

\[
G_JP_J=0,\qquad P_J^2=P_J,\qquad
P_J^TC_J^{-1}=C_J^{-1}P_J.
\]

It maps a trial trace to the nearest simultaneously traction-free trace in the elastic-compliance norm. For time stepping, it is a candidate for the **shared boundary stress-rate update**, not for indiscriminate projection of bulk stress cells. The strain and divergence updates must use compatible shared traces and adjoint/SBP operators; the projector alone is not a proof of global stability.

## 4. New local prototype and tests

Implemented in `src/dental_ae/junction_traction.py`:

- face traction matrix and stacking for arbitrary incident normals;
- isotropic stiffness construction in the stated Voigt convention;
- compliance-metric projector and stress-trace projection;
- rank, traction-residual, idempotence, and compliance-self-adjoint diagnostics.

**Six tests pass**, including an oblique two-face edge, a redundant normal, and preservation of a dyadic stress aligned with the edge. These tests establish local algebraic properties only; they do not test a staggered-grid boundary stencil or a propagating wavefield.

Run:

```bash
python -m pytest tests/test_junction_traction.py -q
```

## 5. Audit of the prior cavity runs

### 5.1 Voxel-cavity energy diagnostic

The latest saved voxel-cavity verification package reports a two-face slot case with 3,300 time steps, 0.5 mm spacing and CFL 0.05. Its energy history is bounded:

| Quantity | Saved value |
|---|---:|
| Maximum cavity energy / initial energy | 1.001088 |
| Minimum cavity energy / initial energy | 0.9983728 |
| Final cavity energy / initial energy | 0.9994514 |
| Reported surface-traction residual | 0.0 |

This is a useful boundedness result for that single synthetic configuration. The same package says the method uses odd ghost reflection for normal traction and clamps shear stresses adjacent to voids. It is a voxelised staircase cavity, not an oblique/curved cavity; it does not establish a general energy theorem. An earlier saved verification snapshot showed explosive growth for a two-face case, so the later bounded run is evidence that a previous instability was corrected for the tested configuration—not proof that all edge/corner configurations are stable.

### 5.2 Matched Deepwave cavity comparison

The saved matched test uses a 3-D rectangular voxel cavity, 0.5 mm grid spacing, 10 ns output interval, a 300 kHz P-wave source, and Deepwave 0.1.1. The initial receiver-state readback relative L2 error is \(1.81\times10^{-8}\). The comparison is nevertheless **not a full-waveform validation**.

An independent recalculation from the archived receiver CSV gives:

| Receiver/window | Relative L2 error | Correlation | Best lag in audit | Result |
|---|---:|---:|---:|---|
| Near receiver x=18.0 mm, 0–2.4 µs | 0.0000843 | 0.999999994 | 0 ns | Strong agreement in this early window |
| Near receiver primary, 0.76–1.55 µs | 0.000000248 | ~1.000000000 | 0 ns | Primary agrees |
| Downstream x=33.5 mm, primary, 2.97–3.76 µs | 0.04875 | 0.99784 | −20 ns | Primary timing/shape broadly agrees; amplitude error remains |
| Downstream x=33.5 mm, full, 2.11–4.61 µs | 0.9343 | 0.61668 | 1.54 µs | Fails full-window waveform comparison |
| Downstream x=33.5 mm, post-primary, 3.76–4.61 µs | 1.3581 | 0.88255 | 70 ns | Large scattered-tail discrepancy |

The saved JSON reports the same qualitative outcome (primary first-arrival agreement but full-window mismatch), with slightly different numerical L2 values. The raw-trace recalculation should be treated as the reproducible diagnostic for the included CSV; regenerate the metric JSON and trace CSV atomically in the next run so their reported values are exactly consistent.

**Important confound:** the saved comparison metadata says the in-repository solver uses periodic outer boundaries while Deepwave uses PML on all six outer faces. The local boundary discretisation also differs from Deepwave's free-surface implementation. Therefore the late-tail error cannot yet be attributed uniquely to the edge closure. The current saved matched comparison records only the x-velocity component at two receivers; it is not a full 3-component, multi-receiver validation.

The audit script regenerates the receiver metrics and comparison plot from the archived CSV.

## 6. What has and has not been established

**Established in the available evidence**

- The local projector has the intended algebraic ranks for face, edge and corner constraints in the tested orientations.
- A prior voxelised two-face cavity run is bounded over 3,300 steps, with small energy variation, in one configuration.
- The existing matched local/Deepwave run has very close initial receiver readback and broadly agrees on the primary downstream arrival.

**Not established**

- A global semi-discrete or fully discrete energy proof for the new rank-aware projector.
- Its integration into the in-repository staggered-grid solver's actual shared edge/corner stress locations.
- Stable behaviour for oblique edges, rotated cavities, trihedral corners, translated grids, high Poisson ratio or refinement sequences.
- Agreement of full receiver waveforms, all three velocity components, or edge-diffraction tails against Deepwave.
- Physical validation using zirconia specimens, calibrated acoustic-emission sources, sensors, fixture and couplant.

## 7. Required next implementation sequence

1. **Use one boundary definition.** Introduce a shared geometric face/edge/corner trace object that owns its incident normals and maps to the actual staggered stress locations.
2. **Apply the rank-aware update.** Constrain the reconstructed boundary stress-rate with \(P_J\). Do not simply overwrite bulk stresses after the constitutive update.
3. **Close the momentum update adjointly.** Derive the discrete divergence/traction term from the same trace operator. Demonstrate the SBP/adjoint identity and zero cavity energy flux. Then derive the fully discrete modified energy and CFL bound for the chosen time integrator.
4. **Remove the outer-boundary confound.** Add a PML to the local solver or otherwise make its outer boundary treatment identical to Deepwave. Match grid, material, time sampling, source injection, receiver interpolation and velocity staggering.
5. **Run a validation ladder.** Single face → orthogonal edge → oblique edge → trihedral corner → finite cuboid cavity → rotated/translated cavity. Record all three velocity components at receivers upstream, downstream, beneath and lateral to the cavity.
6. **Separate waveform windows.** Score direct/primary arrival, face reflection and edge-diffraction windows separately. Report normalized L2 error, correlation, lag, peak-amplitude error, traction residual and energy drift. Add grid refinement and geometry-translation studies.
7. **Use Deepwave as a comparator, not ground truth.** Pin the exact version/backend; compare IVM and PM where supported. Add an independent analytic or spectral-element reference for oblique junction/edge diffraction.

## 8. Narrow novelty/IP positioning

Deepwave already documents 3-D parameter-modified surface handling with special treatment of multi-normal edge/corner cells. The literature also includes energy-stable elastic free-surface finite-difference formulations and parameter-modified irregular-surface methods. The prospective distinction must therefore be framed around the shared rank-aware junction trace, preservation of the edge-parallel admissible stress mode, and a compatible global energy proof—then supported by receiver-waveform evidence. This is a preliminary research distinction, not a patentability or freedom-to-operate opinion.

## 9. Bottom line

The next bottleneck is not merely making the voxel cavity run without blowing up; one saved configuration already does that. The unresolved technical task is to integrate the rank-aware closure into the **actual staggered-grid edge/corner update**, prove the coupled energy identity, and repeat the Deepwave comparison with matched outer boundaries and full 3-component receiver traces. The present package delivers the tested local algebra and a reproducible audit of the current waveform evidence, but it does not claim that solver-level milestone is complete.
