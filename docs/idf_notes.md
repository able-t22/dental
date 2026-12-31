# Draft IDF evidence notes — synthetic-only computational study

## Working title

System and Method for Toolpath-Constrained Dual-Hypothesis Acoustic Emission Inversion and Progressive 3D Subsurface Crack-Source Tracking in Zirconia Dental Milling.

## Proposed technical concept

The proposed computational method compares competing explanations for multi-channel acoustic-emission observations during a simulated zirconia milling process. It reconstructs a voxelised remaining-stock geometry at successive toolpath stages, estimates a possible internal source using multi-channel waveform-coherence inversion, and compares that estimate against a tool-contact-only hypothesis. For a sequence of milling stages, toolpath-anchored and slowly evolving internal-source trajectory models are compared using robust temporal scores.

The intended technical objective is to reduce confusion between tool-contact acoustic activity and a possible internal crack-related source while accounting for simulated changes in stock geometry.

## Implemented computational components

- Synthetic signal generation for tool-contact, internal-crack and chatter-like event classes.
- Five-channel virtual AE acquisition and simplified source-to-sensor propagation.
- Voxelised remaining-stock update along an illustrative single-lane toolpath.
- Time-domain, spectral and inter-sensor feature extraction.
- Supervised event classifiers and AE-only versus toolpath-context comparison.
- Supervised 3D coordinate regression on synthetic internal-source labels.
- TDOA-style inversion baseline.
- Multi-channel waveform-coherence source inversion with coarse-to-fine search.
- Tool-contact versus internal-source hypothesis comparison with an ambiguous outcome.
- Temporal sequence attribution using competing Student-t spatial-temporal scores.
- Kalman random-walk smoothing for estimated internal-source tracks.
- Synthetic robustness sweeps for noise, attenuation, wave-speed mismatch, sensor dropout, stale geometry and trajectory noise/drift.
- Optional leave-one-sensor-out sensitivity spread.
- Independent 3D heterogeneous scalar-acoustic FDTD forward model.
- Cross-forward-model evaluation of ray-trained event classification and 3D coordinate regression under noise, wave-speed and heterogeneity shifts.
- Optional ray-inverse-on-FDTD waveform mismatch stress test.

## Evidence presentation

Only report actual values from a recorded computational run, with random seed, sample count, train/test split, model settings, source sample count, and the explicit label **synthetic-only computational simulation**. The classifier test split is sampled from the simulator distribution. Localisation and temporal robustness also use synthetic propagation and trajectory assumptions.

Do not describe these results as physical crack detection, real milling validation, measured AE acquisition, micro-CT/SEM confirmation, or a working hardware prototype. Do not call sensor-subset spread a calibrated confidence interval or dual-hypothesis scores calibrated probabilities.

## Current limitations

1. The original acoustic forward model is a simplified ray/attenuation surrogate. A separate scalar-acoustic FDTD surrogate is now included, but it is not a validated elastic-wave FEM solver.
2. Wave speed and attenuation are uniform illustrative values; zirconia microstructure, phase composition, anisotropy, porosity, temperature and residual stress are not calibrated.
3. The stock-removal model is a simple voxelised lane rather than production CAM stock simulation.
4. Synthetic wavelets do not reproduce measured AE source physics in dental zirconia.
5. Forward and inverse models share propagation assumptions, so inverse-crime risk remains.
6. The internal-source exclusion zone is a simulation prior, not a physical threshold.
7. Sequence robustness uses idealised trajectories with injected coordinate noise, not AE-derived measured trajectories.
8. The independent FDTD solver uses coarse voxels, assumed fixture/void properties and a scalar wave equation; it does not solve the vector elastic wave equations or fracture mechanics.
9. Cross-model tests show a synthetic domain gap and use relatively small FDTD test sets; their metrics are preliminary and not physical performance estimates.
10. No physical milling, sensor acquisition, micro-CT/SEM validation or hardware prototype has been performed.

## Proposed next validation steps (not yet performed)

- Upgrade the scalar FDTD surrogate to a validated 3D elastic-wave FEM or measured transfer functions.
- Test independent generator and inverse-model assumptions.
- Calibrate material and sensor parameters for the intended zirconia compositions, stock states, holder and sensor placement.
- Perform real zirconia milling experiments with independently verified crack ground truth.
- Validate localisation error, false alarms, ambiguity handling, sensor-dropout tolerance and temporal tracking on held-out physical specimens.

This is technical draft material, not legal advice or a patentability opinion.

## Added 3D elastic-wave computational prototype

A research prototype now advances a three-component displacement field under an isotropic Navier-Cauchy equation. It derives nominal P/S speeds from a configurable room-temperature Y-TZP reference set ([NIST Y-TZP reference](https://srdata.nist.gov/CeramicDataPortal/Elasticity/ZrO2tY): density 6.03 g/cm³, Young's modulus 211 GPa, Poisson's ratio 0.312). A simplified tensile moment-tensor source uses a crack-plane normal to vary synthetic radiation/polarisation; contact and chatter have distinct source families.

A separate experiment runner compares a reference-only model with a model trained across independently generated material and geometry domains. It reports event macro-F1, crack-source coordinate error, and heuristic tree-spread coverage diagnostics.

**New evidence boundary:** this is a collocated-grid computational prototype, not a verified elastic FDTD/FEM solver. Removed stock is a strongly damped low-impedance solid proxy, not air or a traction-free cavity. Material parameters are literature reference values, not measurements of the target dental blank. Crack excitation is not fracture-mechanics derived or experimentally calibrated. Tree-spread intervals are not calibrated uncertainty. All data remain synthetic.

## Updated open technical work

- Verify P/S arrival times, polarisation and energy behaviour in homogeneous analytic benchmarks.
- Demonstrate grid and time-step convergence.
- Compare against an independent staggered-grid elastic solver or finite-element model.
- Improve traction/free-surface handling at milled boundaries.
- Calibrate exact blank, fixture, couplant and AE sensor properties.
- Validate on real zirconia milling signals with independent crack ground truth.

Do not convert synthetic pilot metrics into measured detection accuracy or claim a physical prototype.

## Added homogeneous elastic-wave verification

A verification module and runner now test the elastic solver against homogeneous isotropic P/S plane waves. The 3-D collocated operator is evaluated for longitudinal displacement parallel to propagation and transverse displacement orthogonal to propagation. Its measured phase speeds are compared against the exact discrete derivative symbol and continuum material speeds; cross-polarisation leakage is recorded.

A separate 1-D periodic velocity-stress staggered-grid implementation provides an independent P/S reference. Quarter-period displacement errors are measured over three grid spacings and convergence order is reported. The runner writes reproducible JSON/CSV tables and convergence plots:

    python scripts/run_elastic_verification.py --output elastic_verification --seed 2026

**Scope:** this is homogeneous-medium numerical verification only. The staggered solver is 1-D and does not validate the full 3-D heterogeneous solver, interface reflections, free surfaces, or P/S mode conversion. It is not a comparison against an external full-3D FEM package. The results remain synthetic/numerical, not physical zirconia milling validation.

The verification runner has also been extended with a fixed-grid time-step refinement for the collocated solver's second-order update. P/S plane-wave eigenmodes are held at fixed spatial discretisation while the target 3-D CFL is reduced from 0.4 to 0.2 to 0.1. Residual quarter-period amplitude and observed temporal convergence order are exported separately from the staggered-grid space/time refinement.

## Added 3-D staggered-grid interface verification

An independent-in-repository staggered velocity-stress solver has been added in `src/dental_ae/staggered_elastic_reference.py`. Normal stresses, face velocities and edge shear stresses are spatially staggered. Its time step is based on the fastest P-wave speed in the assigned material fields.

The verification runner in `scripts/run_elastic_interface_verification.py` adds:
- measured P and SV normal-incidence reflection/transmission at a two-material interface, compared with impedance coefficients;
- an analytic oblique P-SV interface solve based on displacement and traction continuity;
- oblique 3-D P and SV packet runs, with divergence/curl energy proxies compared against homogeneous controls to reveal P-to-SV and SV-to-P conversion;
- a flat-top free-surface SH reflection test with explicit zero shear traction and an odd normal-stress ghost condition;
- discrete kinetic-plus-elastic energy tracking.

**Evidence boundary:** this is an original compact research implementation following a staggered velocity-stress finite-difference arrangement, not a third-party validated solver. The interface is planar and welded; the top free surface is flat; x/y boundaries are periodic. The P/SV conversion outputs are field-energy proxies, not calibrated modal fluxes. These tests do not yet validate curved milled boundaries, real crack faces, a zirconia blank, or hardware/sensor coupling. External full-3D FDTD/FEM comparison is still required before calling this a validated forward model.

References: Virieux (1986), DOI 10.1190/1.1442147; Graves (1996), DOI 10.1785/bssa0860041091; Robertsson (1996), DOI 10.1190/1.1444107.

The full verification report also includes a direct matched-grid comparison of the homogeneous P/S phase-speed dispersion of the existing collocated displacement operator and the new 3-D staggered velocity-stress operator. This compares each spatial symbol against its expected discrete value and the continuum reference at identical grid spacings. It remains an operator-level comparison; full transient heterogeneous field agreement with an external solver is still outstanding.

## Added third-party 3-D elastic solver comparison

An optional external benchmark now calls Deepwave 0.1.1, an independently maintained PyTorch wave-propagation package with a 3-D isotropic elastic staggered velocity-stress propagator. It uses a 3-D two-layer model to measure normal-incidence P-wave reflection/transmission and compares receiver traces against analytic impedance coefficients. A second run creates a flat traction-free surface using zero lambda, zero shear modulus and zero buoyancy in vacuum cells, then measures SH reflection.

The runner is `scripts/run_deepwave_reference.py`; the implementation is `src/dental_ae/deepwave_reference.py`. It records solver/library versions, grid and time-step settings, receiver traces, measured coefficients and limitations. GitHub Actions executes it in a separate CPU-PyTorch job and stores the output artifact.

**Evidence boundary:** these are independent numerical comparisons for ideal planar-interface and flat-surface cases only. They are not physical zirconia milling, crack-source, AE sensor or irregular cavity validation. The in-repository staggered solver's conversion proxies remain qualitative until compared with external receiver-component modal decomposition.

The Deepwave comparison has been extended to pass the exact initial staggered P/SV velocity-stress fields from the in-repository model into Deepwave and compare first-arrival receiver-trace windows at both sides of the two-layer interface. It reports relative L2 error, correlation and a match-status flag. The check is deliberately diagnostic: if the wavefields disagree, the solver is marked **not validated** rather than treating execution as evidence of correctness. The free-surface SH case uses a wider finite planar source aperture to reduce diffraction; its measured reflection ratio is reported without assuming it is exactly one.

The Deepwave cross-comparison now applies an explicit coordinate-origin mapping to x-face fields (`vx_0`, `sigmaxy_0`, `sigmaxz_0`) and P receiver indices, with a dedicated unit test. This addresses the different index conventions of the two staggered grids, but does not itself establish numerical equivalence.

A further energy check now records the discrete kinetic-plus-elastic energy history for both P and SV packets in the heterogeneous two-layer interface domain. Maximum/minimum/final energy ratios, finite-history status and CFL are included in the report. This is configuration-specific numerical boundedness evidence, not a proof of stability for general milled geometry.

The in-repository oblique packet initializer was corrected to place (v_x) and (v_z) on their proper staggered z/x coordinates. This removes a half-cell phase inconsistency for nonzero vertical wavenumber. A new analytic initializer test checks the exact component values, and the oblique conversion experiment is rerun after the fix. Earlier P/SV conversion proxy numbers should not be used as final evidence.

The external Deepwave suite now adds a finite 3-D rectangular vacuum slot adjacent to a flat free surface. It compares x/z receiver traces from a flat-top control and a finite-width/finite-length/depth slot model, including downstream, below-slot and lateral-bypass positions. This is a synthetic free-boundary geometry sensitivity check; arbitrary internal vacuum boundaries are not yet supported by the in-repository staggered solver, and the slot is not a measured dental milling geometry.

The Deepwave initial-state mapping has been generalized to all 3-D velocity and shear fields: each velocity shifts along its face-normal axis, and each shear stress shifts along its two staggered axes. A deterministic 3-D array-ramp test covers each component. This aligns the integer-origin conventions but does not establish numerical equivalence without matching receiver traces.

After correcting the oblique packet's staggered velocity sample locations, the CI run (37 tests passed) measured interface-to-homogeneous-control ratios of 2.64 for P-to-SV converted-field proxy (0.02766 versus 0.01050) and 2.70 for SV-to-P (0.01649 versus 0.00612). These are divergence/curl field-energy proxies, not calibrated modal fluxes or experimentally measured conversion coefficients.

The matched Deepwave receiver placement now follows the recorded component axis: P-wave (v_x) receivers shift in x; SV-wave (v_z) receivers shift in z. The mapping is unit-tested; numerical agreement remains judged from the resulting trace metrics.

The matched solver comparator now advances the in-repository staggered model at Deepwave's reported internal timestep and downsamples at the same internal-step ratio as Deepwave's output. Internal and output time steps are stored separately in the result JSON.

The matched-wavefield comparison retains the full x propagation path and source/interface/receiver indices but reduces the transverse y/z grid to 16×16. The packets are normally incident and uniform across y/z, so this changes computational cost without reducing the tested x travel path; Deepwave retains a four-cell PML on the transverse faces.

The in-repository staggered solver now supports a Boolean solid mask via `set_solid_mask()`, allowing a voxelised internal cavity. Normal traction at solid/void faces is imposed through an odd ghost-stress extension, and shear stresses on edge locations touching void cells are clamped to zero. A new synthetic P-packet comparison records receiver-trace changes and energy ratios with and without a rectangular internal void. This is a staircase free-boundary prototype—not a cut-cell or curved-boundary solver—and it is not yet a measured dental milling geometry.

Boundary stability is now being localised through planar-slab, two-face-slot and finite 3-D cavity masks. The planar case is bounded; the finite cavity remains unstable, with energy checkpoints showing growth as the packet reaches it. The intermediate two-face case will determine whether face intersections already trigger the issue.

The current voxel-mask experiment identifies a specific limitation: the single-normal planar slab is stable, but the two-face slot and finite 3-D cavity are not. Both begin exponential energy growth at around step 500; at 3,300 steps their maximum energy ratios are (1.78\times10^{67}) and (3.96\times10^{68}), despite zero masked shear residual. Thus the finite-geometry internal-free-surface prototype is **not validated** and should not be used to support the milling-cavity claim. The planar slab remains a narrow proof of concept only.

Latest completed external Deepwave results: the normal-incidence interface comparison has absolute reflection/transmission coefficient errors 0.0228 and 0.0280. The finite-slot model returns finite traces and slot/flat peak ratios of 0.547–1.001. The flat SH free-surface ratio is only 0.698 versus ideal 1.0. The same-internal-timestep matched initial-field comparison remains **NOT VALIDATED**, with best-lag relative L2 errors 0.736–0.874 and some SV best lags at the ±200-sample search boundary.

## Latest numerical milestone: intersecting-face energy correction and finite-cavity cross-check

The initial voxel-cavity solver showed exponential energy growth when a wave reached intersecting free surfaces. A discrete power-balance analysis identified a staggered-derivative error in the x-y shear contribution to the y-velocity update. That derivative now uses the forward x-face difference at the y-velocity location, and the discrete energy uses half dual-volume weights at solid/void velocity faces. A random-field regression test evaluates the semi-discrete momentum/strain power identity on a 3-D cavity mask; its corrected relative residual is approximately 2.5e-16.

The corrected code was tested for 3,300 steps. Maximum energy ratios were approximately 1.00109× initial for the two-face slot and 1.00085× for the finite 3-D cavity. The full Python test suite passed 44 tests in CI. This is boundedness evidence for the tested masks and numerical configuration, not a general stability theorem or a physical validation result.

A separate matched-initial-state comparison now evaluates a finite rectangular 3-D cavity against Deepwave 0.1.1. Deepwave's ambiguous wavefield-extent inference was resolved by adding a domain anchor outside its smaller padded-region interpretation; the reported model extent is [72,72,112], and initial receiver-state readback relative L2 error is 1.81e-8. At the two receiver locations, the primary P-arrival gate is defined a priori using a half-width of 1.1 sigma_x/c_P = 0.39366 microseconds and a ±5-sample timing tolerance. Upstream primary-arrival relative L2 error is 2.48e-7 with zero-sample lag. Downstream primary-arrival relative L2 error is 0.04338, correlation 0.99826 and best lag −1 sample (−10 ns). Both primary-arrival gates pass; the local energy maximum in this matched run is 1.00587× initial.

**The complete receiver waveforms do not pass validation.** The downstream late scattered/reflected tail differs from Deepwave outside the primary-arrival window, and the separate homogeneous/two-layer matched P/SV comparisons remain NOT VALIDATED. The result supports initial-state consistency and primary transmitted P-packet agreement for one synthetic finite-cavity case only. It does not validate all waveform coda, mode conversion, curved milled geometries, fracture-source physics, zirconia grain structure, sensors/fixture coupling, physical milling, or measured crack localisation. The earlier exponential-growth metrics above were produced by the superseded derivative implementation and should not be cited as the current numerical result.
