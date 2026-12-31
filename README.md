# Zirconia Dental Milling — Synthetic AE Research Prototype

**Current working invention title:** *System and Method for Toolpath-Constrained Dual-Hypothesis Acoustic Emission Inversion and Progressive 3D Subsurface Crack-Source Tracking in Zirconia Dental Milling.*

This repository contains a reproducible, **synthetic-only computational study** of a proposed acoustic-emission monitoring concept for zirconia dental milling.

## Evidence boundary

- All AE waveforms, event labels, source coordinates, toolpath stages, and crack trajectories are generated synthetically.
- No physical zirconia milling, sensor acquisition, micro-CT/SEM inspection, or hardware prototype is claimed.
- The acoustic propagation model is a simplified ray/attenuation surrogate. It is not a validated elastic-wave finite-element model.
- Numerical results describe behaviour inside the simulator only; they do not demonstrate real-world crack-detection performance.
- This code does not establish patent novelty, inventive step, freedom to operate, clinical utility, or VIT IDF acceptance.

## Main computational concepts

1. Synthetic multi-sensor AE generation for tool-contact, internal-crack and chatter-like events.
2. Voxelised remaining-stock geometry updated along an illustrative milling toolpath.
3. Geometry-aware acoustic propagation and multi-channel waveform-coherence inversion.
4. Competing tool-contact and internal-source hypotheses with an explicit ambiguous decision.
5. Temporal attribution of toolpath-following tracks versus slowly evolving internal-source tracks.
6. Localisation sensitivity to noise, attenuation, wave-speed mismatch, sensor dropout and stale geometry.
7. Leave-one-sensor-out localisation spread as a sensitivity diagnostic (not a calibrated confidence interval).

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest

# Baseline pipeline
python scripts/run_experiments.py --samples 900 --localisation-samples 12 --output outputs

# Current v2 pipeline
python scripts/run_v2.py --samples 900 --localisation-samples 12 --seed 42 --output research_outputs_v2

# Optional sensor-subset sensitivity analysis (after run_v2)
python scripts/run_sensor_sensitivity.py --input research_outputs_v2 --events 3
```

## Independent forward-model validation

The project now includes `fdtd_forward.py`, a separate 3D heterogeneous **scalar-acoustic** finite-difference time-domain (FDTD) surrogate. Unlike the ray simulator, it advances a variable-coefficient wave equation on a spatial grid, uses a distinct fixture/void/material medium, and applies a boundary sponge. It is used to test whether models trained on the ray-generated signals transfer to a different synthetic forward model.

Run:

```bash
python scripts/run_independent_validation.py --ray-samples 600 --fdtd-per-class 6 --output independent_validation
```

The validation report compares ray-model held-out performance with independent FDTD domains under nominal conditions, doubled noise, a wave-speed shift, and doubled heterogeneity. It also evaluates a ray-trained coordinate regressor on FDTD crack events. By default, the script additionally applies the ray waveform inverse to a small subset of FDTD signals as a deliberate model-mismatch stress test.

**Important:** the FDTD solver is a scalar acoustic surrogate, not a full elastic-wave solver and not calibrated to zirconia. Cross-model results remain synthetic-only and do not represent physical validation. A visible performance drop is a generalisation gap to investigate, not a failure to conceal.

## Repository layout

- `src/dental_ae/`: synthetic data, geometry, acoustic surrogate, features, models, localisation, tracking and plotting.
- `src/dental_ae/waveform_inversion.py`: vectorised multi-channel waveform-coherence localisation.
- `src/dental_ae/track_attribution.py`: competing spatial-temporal source-track scoring.
- `src/dental_ae/robustness_v2.py`: localisation and trajectory-noise sensitivity sweeps.
- `src/dental_ae/localisation_uncertainty.py`: leave-one-sensor-out sensitivity diagnostics.
- `scripts/run_v2.py`: current integrated synthetic experiment runner.
- `scripts/run_sensor_sensitivity.py`: optional sensor-subset sensitivity analysis.
- `tests/`: unit tests, including four-sensor and sensor-subset handling.
- `docs/methodology.md`: mathematical assumptions and validation boundaries.
- `docs/idf_notes.md`: draft IDF evidence notes.

## GitHub Actions experiment

From the repository's **Actions** tab, select **Synthetic zirconia AE experiment**, choose a sample count, localisation subset and random seed, then run the workflow. It generates the v2 synthetic dataset, metrics, plots, trained models, localisation results, robustness results, sensor-subset sensitivity files, and the independent FDTD cross-model validation. Outputs are uploaded as a downloadable workflow artifact (14-day retention).

The workflow is manually triggered; pushing code does not automatically run the full experiment.

## Reproducibility

The scripts accept fixed random seeds and export JSON/CSV summaries and figures. Keep configuration, code version, split strategy, and evidence limitations with every reported metric. Held-out synthetic events measure generalisation within the generator distribution, not independent physical validation.

## Responsible interpretation

Do not describe synthetic metrics as actual milling experiments, measured acoustic emissions, validated crack detection, or physical prototype results. The next scientific step beyond this computational concept is an independently validated elastic-wave forward model and experiments using real zirconia specimens with independently confirmed crack ground truth.

## 3D vector-elastodynamic research prototype

A new source module, src/dental_ae/elastic_fdtd.py, adds a coarse 3D, three-component displacement-wave model using an isotropic Navier-Cauchy constitutive relation. It derives nominal longitudinal (P) and shear (S) speeds from configurable density, Young's modulus and Poisson's ratio. The default reference is a room-temperature Y-TZP parameter set from the NIST Ceramics Data Portal (density 6.03 g/cm³, E=211 GPa, nu=0.312); the speeds are calculated from isotropic equations, not measured on the target blank.

The internal-crack source is a simplified tensile moment-tensor excitation with a configurable crack-plane normal, allowing the generated displacement polarisation to change with source orientation. Contact and chatter use separate directional source and temporal pulse surrogates. Data are recorded as five virtual sensors × three displacement components × time samples.

Run the multi-domain synthetic validation:

    python scripts/run_elastic_validation.py --train-per-class 4 --test-per-class 3 --seed 2026 --output elastic_validation

The study compares a model trained only on reference 3Y-TZP conditions against one trained across reference, material-shifted and geometry-shifted synthetic domains. It reports classification macro-F1, 3D source localisation error, and empirical coverage of tree-ensemble quantile ranges. Tree spread is a heuristic diagnostic, not calibrated uncertainty.

**Model boundary:** this is an early collocated-grid elastodynamic prototype. It has not been verified against analytical P/S arrival benchmarks, grid-convergence tests or an independent staggered-grid/FEM solver. Interfaces use a highly damped, low-impedance solid proxy for removed stock—not air or a traction-free surface. Fixture and sensor coupling are not calibrated. This is synthetic computational work only; it is not physical zirconia milling validation.

## Elastic solver numerical verification

The repository also contains a verification layer independent of the training classifiers:

    python scripts/run_elastic_verification.py --output elastic_verification --seed 2026

It performs (1) homogeneous 3-D P- and S-plane-wave checks on the collocated stress-divergence operator, including cross-polarisation leakage and a comparison against the exact discrete derivative symbol; and (2) a separate 1-D velocity-stress staggered-grid reference for P and S waves, with quarter-period waveform error measured across three grid spacings. The report exports JSON, CSV tables and convergence plots.

The staggered reference is an independent **1-D homogeneous benchmark**, not a full 3-D comparison of the heterogeneous code with a validated solver. These checks do not verify material-interface reflections, free surfaces, or mode conversion. All verification remains numerical and synthetic.

The verification runner also performs a **fixed-grid time-step convergence** check using the same undamped second-order recurrence as the collocated solver. At a fixed 0.5 mm grid, it decreases the target 3-D CFL from 0.4 to 0.2 to 0.1 and measures quarter-period residual amplitude for P and S modes. This separates temporal error from the joint space/time refinement in the staggered reference.

## 3-D staggered-grid interface and free-surface verification

A separate reference implementation is provided in `src/dental_ae/staggered_elastic_reference.py`. It advances three particle-velocity components and six stress components on a Virieux-style staggered arrangement. It is independent of the collocated displacement update used in `elastic_fdtd.py`, but it is an in-repository research implementation—not a third-party certified reference package.

Run the interface study:

    python scripts/run_elastic_interface_verification.py --output elastic_interface_verification

The experiment contains:
- Normal-incidence P and SV pulse packets at a two-material planar interface. Measured particle-velocity reflection/transmission is compared with analytic impedance coefficients.
- An analytic isotropic P-SV Zoeppritz solve enforcing displacement and traction continuity for oblique incidence.
- Oblique P and SV packets in the 3-D staggered solver. Divergence/curl field-energy proxies are compared between the two-material case and a homogeneous control to expose P-to-SV and SV-to-P conversion.
- A flat-top free-surface SH packet test. The discrete normal-stress ghost reflection and zero shear traction are checked, and the reflected particle velocity is measured.
- A discrete kinetic-plus-elastic energy diagnostic.

The report is synthetic/numerical only. The small solver uses periodic lateral boundaries, a planar two-layer interface, and a flat top surface. Its free-surface treatment is a prototype boundary condition, not a verified high-order topographic boundary method. The 3-D conversion metrics are field-energy proxies, not calibrated modal energy fluxes. The staggered solver has not been compared against an external full-3D code or FEM package, and the material values are not specimen-calibrated.

Relevant literature for the numerical method: Virieux (1986), DOI 10.1190/1.1442147; Graves (1996), DOI 10.1785/bssa0860041091; Robertsson (1996), DOI 10.1190/1.1444107.

The report additionally compares the homogeneous phase-speed dispersion of the original collocated operator and the independent staggered-grid operator at identical 2.0, 1.0 and 0.5 mm spacings. The operator comparison is analytical at the discrete-symbol level; it does not imply the two complete heterogeneous wavefield solvers have already been benchmarked against an external package.

## Independent third-party 3-D elastic reference

An optional external benchmark now uses [Deepwave](https://github.com/ar4/deepwave), an independently maintained PyTorch wave-propagation package with a stable 3-D isotropic elastic propagator, staggered velocity-stress fields, absorbing PMLs, and a vacuum-cell free-surface method. Install CPU PyTorch first, then Deepwave 0.1.1:

    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install deepwave==0.1.1

Run:

    python scripts/run_deepwave_reference.py --output deepwave_reference

The run includes a 3-D two-layer normal-incidence P-wave interface with reflection/transmission measured from receiver traces and compared to impedance coefficients, plus a flat-top SH reflection with Deepwave's vacuum-cell traction-free surface. The code and configuration are recorded in JSON/CSV outputs. GitHub Actions runs this separately from the core tests because it requires PyTorch.

This external comparison is independent numerical corroboration for those two idealised cases. It is not a full benchmark of irregular milled zirconia geometry, fracture-source radiation, or calibrated sensor coupling. The in-repository staggered solver remains a research implementation and its mode-conversion energy proxies are still qualitative.

The external suite also passes a common initial two-layer P/SV wavefield to both the in-repository staggered solver and Deepwave, then records receiver traces at matched locations. It compares only the predicted first-arrival windows and reports correlation, relative L2 error, and an explicit match-status field. This is a diagnostic: a material mismatch is recorded as **not validated**, not treated as a successful benchmark. The flat-surface SH run uses a finite planar aperture; its measured amplitude ratio is not assumed to equal the ideal plane-wave value unless the aperture/time-window check supports that interpretation.

The matched solver comparison explicitly re-indexes x-face velocity and x-oriented shear-stress arrays to reconcile the different integer-origin convention of the two staggered grids; P and SV receiver indices are adjusted according to their component locations. This mapping has a dedicated unit test.

The in-repository interface report now records discrete energy histories for both P- and SV-wave packets in the **heterogeneous two-layer model**. These are separate from the homogeneous periodic and free-surface energy checks; all three are reported in the JSON output and `heterogeneous_energy_metrics.csv`.

The staggered packet initializer also uses component-specific coordinates for oblique waves: (v_x) is evaluated at x-face/z-cell-centre locations and (v_z) at x-cell-centre/z-face locations. A regression test checks both component samples against the analytic packet phase for nonzero (k_z). The P-to-SV and SV-to-P energy proxies are therefore regenerated with the corrected oblique initialization; older plots should be treated as superseded.

The optional Deepwave suite now also includes a finite-width rectangular milled-slot surrogate. A flat-top control and a model with a finite-length, finite-width and finite-depth vacuum slot are run with identical sources and receivers. It reports flat-versus-slot receiver traces for x- and z-velocity components, including downstream, below-slot and lateral-bypass receivers. The slot's vacuum cells use zero Lamé parameters and zero buoyancy. This is a topographic free-surface sensitivity experiment; it is not a measured dental toolpath or a physical zirconia milling test.

The state-transfer helper now re-indexes all six staggered velocity/shear components across x, y and z face locations, not only the x-oriented fields. A 3-D array-ramp test verifies each component mapping and zero-fills unused terminal face planes.

After correcting the oblique initial velocity locations, the two-material 3-D conversion pilot produced interface-to-homogeneous-control ratios of 2.64 (P→SV proxy) and 2.70 (SV→P proxy). The report labels these as divergence/curl field-energy proxies, not modal energy-flux coefficients.

Matched Deepwave receiver coordinates are also component-specific: P comparison uses the (v_x) receiver shifted along x, while SV comparison uses the (v_z) receiver shifted along z. The helper is covered by regression tests so the receiver samples are taken at the same physical staggered coordinate.

For matched wavefield comparison, the in-repository solver now advances at Deepwave's reported internal time step and records after the same number of internal substeps per output sample. This avoids comparing a single local update against a Deepwave output sample that represents multiple internal updates. The JSON records both internal and output timesteps separately.

The matched-wavefield comparison retains the full x propagation path and source/interface/receiver indices but reduces the transverse y/z grid to 16×16. The packets are normally incident and uniform across y/z, so this changes computational cost without reducing the tested x travel path; Deepwave retains a four-cell PML on the transverse faces.

## In-repository voxelised internal free-boundary prototype

The in-repository 3-D staggered solver now accepts a Boolean solid-cell mask through `StaggeredElasticFDTD3D.set_solid_mask()`. It supports a staircase voxelised void/cavity inside the solid: normal traction is imposed with an odd ghost-stress extension at solid/void faces; shear stresses on edge locations touching any void cell are set to zero; velocities in fully void faces are suppressed. A synthetic P-packet run compares a receiver trace with and without a rectangular internal void and records energy-history ratios and the discrete shear-traction residual.

This is a prototype for voxelised internal free surfaces, not a high-order cut-cell or curved-boundary solver. The normal traction is enforced by the ghost rule, while the reported internal surface residual directly measures the masked shear components. The rectangular internal void is not yet a CAD/toolpath-derived milled geometry; physical crack faces and measured zirconia are not represented.

To localise the finite-cavity instability, the interface report now compares three masks: a planar slab (one normal direction), a two-face slot (finite in x and y, full-span in z), and a fully finite 3-D rectangular cavity. Energy checkpoints every 100 steps are included for the full-slot comparison. The slab test is a passing bounded-energy case; the fully finite cavity remains explicitly unstable at the tested horizon, and the intermediate geometry is intended to identify whether the first failure is associated with intersecting faces or 3-D corners.

The latest staged-mask report (41 tests passed before the additional planar-slab export) found that the two-face and finite-slot masks are both unstable. In both, energy first exceeds 1.5× around step 500; by step 3,300 the two-face maximum is (1.78\times10^{67}) and the finite-slot maximum is (3.96\times10^{68}). Their masked shear-traction residuals are zero, but the energy blow-up makes them invalid as propagation results. The single-normal planar slab is the stable control. The report now exports all three geometry cases side by side; the finite/intersecting-face mask is **not validated**.

### External-reference and internal-boundary evidence summary

The latest completed Deepwave 0.1.1 suite executed all synthetic models. The normal-incidence interface comparison had absolute errors of 0.0228 in the particle-velocity reflection coefficient and 0.0280 in transmission. The flat free-surface SH amplitude ratio was 0.698 versus the ideal unit magnitude, so that ideal-reflection case is not a close match. The finite slot produced finite receiver traces, with slot/flat peak ratios spanning 0.547–1.001 across the eight component/receiver channels.

The matched initial-wavefield comparison used the same internal timestep in both solvers, but remains explicitly **NOT VALIDATED**: best-lag relative L2 errors span 0.736–0.874 across homogeneous and two-layer P/SV receiver traces; best correlations span 0.668–0.969, and some SV lags hit the ±200-sample search limit. The comparison therefore does not validate the in-repository staggered propagator against Deepwave.

For the in-repository voxel mask, the one-normal-direction planar slab remained bounded at 1.126× initial energy. Intersecting-face cases did not: the two-face slot reached 1.78e67× and the finite rectangular cavity 3.96e68× by step 3,300, with growth first exceeding 1.5× at step 500. The finite-cavity mask is not validated and must not be used to support the dental milling cavity claim.


### Superseding voxel-cavity boundary verification (2026-12-31)

The earlier voxel-mask blow-up was traced to a non-adjoint staggered shear-force term in the (y)-momentum update. The (xy)-shear force now uses the discrete adjoint of the (x)-derivative in the (xy) shear-strain update. The energy diagnostic also uses half-cell dual volumes for velocity degrees of freedom on solid/void faces. These changes supersede the earlier (10^{67})–(10^{68}) energy-growth results reported for this prototype.

On randomized admissible fields, the normalized semi-discrete power imbalance was 0 for the planar slab, (1.10\times10^{-16}) for the two-face slot, and (1.20\times10^{-16}) for the finite slot. In 3,300-step synthetic propagation runs at CFL 0.05 and 0.5 mm grid spacing, maximum energy ratios were 1.00216 (planar slab), 1.00109 (two-face slot), and 1.00085 (finite 3-D slot). This demonstrates bounded energy for these tested configurations; it is not a proof for arbitrary voxel geometries.

A matched initial-wavefield comparison was added against Deepwave 0.1.1 for a rectangular voxel cavity. All local/Deepwave receiver traces were finite and the temporal output intervals were matched (Deepwave internal step 5.165 ns, step ratio 2; local CFL after timestep matching 0.125). Across eight (v_x/v_z) receiver comparisons, five met the diagnostic best-lag thresholds (correlation at least 0.90 and relative L2 error at most 0.30). The lateral-bypass (v_x), upstream (v_z), and lateral-bypass (v_z) traces did not. Zero-lag first-arrival relative L2 errors were 0.61–1.23, and best-lag shifts were 7–28 output samples. The cavity comparison therefore remains **NOT VALIDATED overall**; best-lag alignment is diagnostic and does not erase the timing mismatch.

The independent homogeneous and planar two-layer matched-field comparisons also remain **NOT VALIDATED**. The corrected cavity boundary is a numerical milestone, not validation of AE fracture-source inversion, curved toolpath geometry, anisotropic zirconia, microstructure, sensors, fixtures, or physical milling. All results remain synthetic.
